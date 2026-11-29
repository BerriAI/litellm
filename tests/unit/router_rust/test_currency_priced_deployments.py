import json
from decimal import Decimal
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.litellm_core_utils.deployment_pricing_currency import DEPLOYMENT_PRICE_ENTRY_METADATA, PRICING_SOURCE_KEY
from litellm.router_api import ChangeSet
from litellm.router_python_host import Endpoint, PythonHost
from litellm.router_rust.invoke.shaping import Shaping, update_kwargs_with_deployment
from litellm.types.router import Deployment

DEPLOYMENT_ID: Final = "eur-deployment"
SHAPING: Final = Shaping(
    default_litellm_params={},
    timeout=None,
    explicit_timeout=None,
    request_timeout=None,
    stream_timeout=None,
    cache_responses=False,
)


def _eur_entry(usd_per_eur: str = "1.2", deployment_id: str = DEPLOYMENT_ID) -> dict[str, object]:
    return {
        "model_name": "on-prem",
        "litellm_params": {
            "model": "openai/on-prem-model",
            "api_key": "sk-test",
            "api_base": "https://on-prem.test/v1",
            "input_cost_per_token": 1.8e-06,
            "output_cost_per_token": 0,
            "tiered_pricing": [{"range": [0, 1000], "input_cost_per_token": 1e-06}],
            "pricing_currency": "EUR",
            "usd_per_currency_unit": usd_per_eur,
        },
        "model_info": {"id": deployment_id},
    }


def _usd_entry() -> dict[str, object]:
    return {
        "model_name": "on-prem",
        "litellm_params": {"model": "openai/on-prem-usd", "api_key": "sk-test", "input_cost_per_token": 2e-06},
        "model_info": {"id": "usd-deployment"},
    }


def _served(router: Router, deployment_id: str = DEPLOYMENT_ID) -> Deployment:
    deployment: Final = router.registry().deployment(deployment_id)
    assert deployment is not None
    return deployment


def test_a_configured_currency_deployment_is_served_and_registered_in_usd():
    router: Final = Router(model_list=[_eur_entry()])

    served: Final = _served(router)
    params: Final = served.litellm_params.model_dump(exclude_none=True)
    assert (params["input_cost_per_token"], params["output_cost_per_token"]) == (2.16e-06, 0.0)
    assert params["tiered_pricing"] == [{"range": [0, 1000], "input_cost_per_token": 1.2e-06}]
    assert {"pricing_currency", "usd_per_currency_unit"}.isdisjoint(params)
    assert served.model_info.model_dump()[PRICING_SOURCE_KEY]["currency"] == "EUR"
    registered: Final = litellm.model_cost[DEPLOYMENT_ID]
    assert registered["input_cost_per_token"] == 2.16e-06
    assert PRICING_SOURCE_KEY not in registered


def test_a_configured_currency_deployment_with_an_unusable_rate_is_refused():
    with pytest.raises(ValueError, match="usd_per_currency_unit"):
        Router(model_list=[_eur_entry(usd_per_eur="0")])


def test_upserting_the_stored_form_of_a_served_currency_deployment_changes_nothing():
    router: Final = Router(model_list=[_eur_entry()])
    stored: Final = Deployment(**_served(router).to_json(exclude_none=True))

    assert router.apply(ChangeSet(upsert=[stored])).upserted[0] is None
    assert _served(router).litellm_params.input_cost_per_token == 2.16e-06


def test_a_rate_change_through_upsert_reconverts_the_served_prices():
    router: Final = Router(model_list=[_eur_entry()])
    changed: Final = _eur_entry(usd_per_eur="1.5")

    router.apply(ChangeSet(upsert=[Deployment(**changed)]))

    assert _served(router).litellm_params.input_cost_per_token == pytest.approx(2.7e-06)
    assert litellm.model_cost[DEPLOYMENT_ID]["input_cost_per_token"] == pytest.approx(2.7e-06)


def test_a_shaped_call_keeps_its_prices_when_the_deployment_is_edited_and_a_fallback_drops_them():
    router: Final = Router(model_list=[_eur_entry(), _usd_entry()])
    kwargs: Final[dict[str, object]] = {"metadata": {}}

    update_kwargs_with_deployment(SHAPING, _served(router).to_json(exclude_none=True), kwargs, usage=None)
    metadata: Final = kwargs["metadata"]
    assert isinstance(metadata, dict)
    held: Final = metadata[DEPLOYMENT_PRICE_ENTRY_METADATA]
    router.apply(ChangeSet(upsert=[Deployment(**_eur_entry(usd_per_eur="3.0"))]))

    assert held["input_cost_per_token"] == 2.16e-06
    assert held["tiered_pricing"] == [{"range": [0, 1000], "input_cost_per_token": 1.2e-06}]
    assert PRICING_SOURCE_KEY not in held

    update_kwargs_with_deployment(
        SHAPING, _served(router, "usd-deployment").to_json(exclude_none=True), kwargs, usage=None
    )
    assert DEPLOYMENT_PRICE_ENTRY_METADATA not in metadata


def _shaped_logging(router: Router, deployment_ids: tuple[str, ...], kwargs: dict[str, object]):
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.per_call_pricing import per_call_model_info

    logging_obj: Final = Logging(
        model="on-prem-model",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        litellm_call_id="currency-priced-call",
        function_id="fn",
    )
    for deployment_id in deployment_ids:
        served = _served(router, deployment_id)
        update_kwargs_with_deployment(SHAPING, served.to_json(exclude_none=True), kwargs, usage=None)
        params = {**served.litellm_params.model_dump(exclude_none=True), "metadata": kwargs["metadata"]}
        model = str(params["model"]).removeprefix("openai/")
        logging_obj.update_environment_variables(
            model=model, user="", optional_params={}, litellm_params=params, custom_llm_provider="openai"
        )
        logging_obj.set_per_call_pricing(per_call_model_info(model, "openai", params, "chat"))
    return logging_obj


def _billed(logging_obj, prompt_tokens: int = 10, completion_tokens: int = 5) -> float:
    response: Final = litellm.ModelResponse(
        model="on-prem-model",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
        usage=litellm.Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
    return logging_obj.response_cost_calculator(result=response)


def _huf_entry() -> dict[str, object]:
    return {
        "model_name": "on-prem-backup",
        "litellm_params": {
            "model": "openai/on-prem-backup",
            "api_key": "sk-test",
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "pricing_currency": "HUF",
            "usd_per_currency_unit": "0.003",
        },
        "model_info": {"id": "huf-deployment"},
    }


def test_a_fallback_attempt_is_billed_at_the_prices_of_the_deployment_it_fell_back_to():
    router: Final = Router(model_list=[_eur_entry(), _huf_entry()])

    logging_obj: Final = _shaped_logging(router, (DEPLOYMENT_ID, "huf-deployment"), {"metadata": {}})

    assert _billed(logging_obj) == pytest.approx(10 * 3e-06 + 5 * 6e-06)


def test_a_call_keeps_the_maintained_rate_it_was_routed_with_for_the_direction_its_deployment_does_not_price(
    monkeypatch,
):
    from litellm.litellm_core_utils.model_cost_table import changed_in_place

    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "sk-test",
                    "input_cost_per_token": 1e-06,
                    "pricing_currency": "EUR",
                    "usd_per_currency_unit": "1.2",
                },
                "model_info": {"id": "eur-gpt"},
            }
        ]
    )
    kwargs: Final[dict[str, object]] = {"metadata": {}}
    logging_obj: Final = _shaped_logging(router, ("eur-gpt",), kwargs)
    routed_output_rate: Final = litellm.model_cost["gpt-4o"]["output_cost_per_token"]

    monkeypatch.setitem(litellm.model_cost["gpt-4o"], "output_cost_per_token", routed_output_rate * 10)
    changed_in_place()

    assert _billed(logging_obj) == pytest.approx(10 * 1.2e-06 + 5 * routed_output_rate)


def test_a_backend_missing_from_the_catalog_without_a_declared_provider_still_prices_the_call():
    router: Final = Router(model_list=[_huf_entry()])
    kwargs: Final[dict[str, object]] = {"metadata": {}}

    logging_obj: Final = _shaped_logging(router, ("huf-deployment",), kwargs)
    metadata: Final = kwargs["metadata"]
    assert isinstance(metadata, dict)
    held: Final = metadata[DEPLOYMENT_PRICE_ENTRY_METADATA]
    entry: Final = logging_obj.deployment_price_entry()

    assert held.get("litellm_provider", "unset") is not None
    assert entry is not None and entry["litellm_provider"] == "openai"
    assert _billed(logging_obj) == pytest.approx(10 * 3e-06 + 5 * 6e-06)


class _CatalogMissHost(PythonHost):
    __slots__ = ()

    def invoke(self, op: str) -> Endpoint:
        if op != "get_model_info":
            return super().invoke(op)

        def unmapped(model: str, custom_llm_provider: str | None = None) -> object:
            raise ValueError(f"{model} is not mapped")

        return unmapped


def test_a_held_entry_for_a_backend_the_catalog_does_not_know_keeps_the_call_provider():
    from litellm.litellm_core_utils.per_call_pricing import per_call_model_info
    from litellm.router_rust.surface.registry import selected_price_entry

    router: Final = Router(model_list=[_huf_entry()])
    held: Final = selected_price_entry(_CatalogMissHost(), _served(router, "huf-deployment").to_json(exclude_none=True))
    assert held is not None
    assert "litellm_provider" not in held

    entry: Final = per_call_model_info(
        "on-prem-backup",
        "openai",
        {
            "metadata": {"model_info": {"id": "huf-deployment"}, DEPLOYMENT_PRICE_ENTRY_METADATA: dict(held)},
            "input_cost_per_token": 3e-06,
            "output_cost_per_token": 6e-06,
        },
        "chat",
    )

    assert entry is not None
    assert (entry["litellm_provider"], entry["input_cost_per_token"]) == ("openai", 3e-06)


def test_adding_a_currency_deployment_serves_and_registers_it_in_usd():
    router: Final = Router(model_list=[_usd_entry()])

    router.add_deployment(Deployment(**_eur_entry()))

    assert _served(router).litellm_params.input_cost_per_token == 2.16e-06
    assert litellm.model_cost[DEPLOYMENT_ID]["input_cost_per_token"] == 2.16e-06


@pytest.mark.parametrize("rate", ["1e300", "1e-300"], ids=["huge-rate", "tiny-rate"])
def test_a_deployment_saved_at_an_extreme_rate_reloads_into_the_router_at_its_usd_prices(rate):
    from litellm.proxy.management_endpoints.model_management_endpoints import currency_priced_deployment

    entry: Final = _eur_entry(usd_per_eur=rate)
    saved: Final = currency_priced_deployment(Deployment(**entry))
    stored_row: Final = json.loads(json.dumps(saved.model_dump(exclude_none=True, mode="json")))

    model_info: Final = stored_row["model_info"]
    assert isinstance(model_info, dict)
    stored_source: Final = model_info[PRICING_SOURCE_KEY]
    assert isinstance(stored_source, dict)
    assert Decimal(stored_source["usd_per_currency_unit"]) == Decimal(rate)
    usd_prices: Final = (saved.litellm_params.input_cost_per_token, saved.litellm_params.output_cost_per_token)

    router: Final = Router(model_list=[stored_row])
    _assert_served_at(router, usd_prices, stored_source)
    for _ in range(2):
        router.apply(ChangeSet(upsert=[Deployment(**stored_row)]))
        _assert_served_at(router, usd_prices, stored_source)


def _assert_served_at(
    router: Router, usd_prices: tuple[float | None, float | None], stored_source: dict[str, object]
) -> None:
    served: Final = _served(router)
    assert (served.litellm_params.input_cost_per_token, served.litellm_params.output_cost_per_token) == usd_prices
    registered: Final = litellm.model_cost[DEPLOYMENT_ID]
    assert (registered["input_cost_per_token"], registered["output_cost_per_token"]) == usd_prices
    assert served.model_info.model_dump(exclude_none=True, mode="json")[PRICING_SOURCE_KEY] == stored_source


def test_a_strategy_router_deployment_holds_no_price_entry_so_its_target_deployment_prices_the_call():
    from litellm.router_rust.surface.registry import selected_price_entry

    router: Final = Router(model_list=[_eur_entry()])
    served: Final = _served(router).to_json(exclude_none=True)
    strategy_router: Final = {
        **served,
        "litellm_params": {**served["litellm_params"], "model": "auto_router/complexity_router"},
    }

    assert selected_price_entry(PythonHost(), served) is not None
    assert selected_price_entry(PythonHost(), strategy_router) is None


def test_a_held_entry_keeps_the_backend_decisions_rates_only_for_the_prices_the_deployment_does_not_set(
    monkeypatch,
):
    from litellm.router_rust.surface.registry import selected_price_entry

    backend_row: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 2e-06,
        "input_cost_per_token_decisions": 6e-06,
        "output_cost_per_token_decisions": 7e-06,
    }
    monkeypatch.setitem(litellm.model_cost, "decisions-backend", backend_row)
    router: Final = Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {
                    "model": "openai/decisions-backend",
                    "api_key": "sk-test",
                    "input_cost_per_token": 2.5e-06,
                    "pricing_currency": "EUR",
                    "usd_per_currency_unit": "1.2",
                },
                "model_info": {"id": "eur-decider"},
            }
        ]
    )

    held: Final = selected_price_entry(PythonHost(), _served(router, "eur-decider").to_json(exclude_none=True))
    monkeypatch.setitem(backend_row, "output_cost_per_token_decisions", 7e-05)

    assert held is not None
    assert held["input_cost_per_token"] == pytest.approx(3e-06)
    assert "input_cost_per_token_decisions" not in held
    assert held["output_cost_per_token_decisions"] == 7e-06


def _seed_vertex_search_price(monkeypatch, price: float) -> None:
    from litellm.litellm_core_utils.model_cost_table import changed_in_place

    monkeypatch.setitem(
        litellm.model_cost,
        "vertex_ai/search_api",
        {"input_cost_per_query": price, "litellm_provider": "vertex_ai", "mode": "vector_store"},
    )
    changed_in_place()


@pytest.mark.parametrize("entered_query_price", [0.01, 0.0], ids=["priced", "free"])
def test_a_routed_vertex_search_is_billed_the_query_price_held_when_it_was_routed(monkeypatch, entered_query_price):
    from litellm.cost_calculator import cost_per_token
    from litellm.litellm_core_utils.per_call_pricing import per_call_model_info
    from litellm.router_rust.surface.registry import selected_price_entry

    _seed_vertex_search_price(monkeypatch, 0.5)
    router: Final = Router(
        model_list=[
            {
                "model_name": "search",
                "litellm_params": {
                    "model": "vertex_ai/search_api",
                    "vertex_project": "on-prem-project",
                    "vertex_location": "global",
                    "input_cost_per_query": entered_query_price,
                    "pricing_currency": "EUR",
                    "usd_per_currency_unit": "1.2",
                },
                "model_info": {"id": "vertex-search-deployment"},
            }
        ]
    )
    served: Final = _served(router, "vertex-search-deployment").to_json(exclude_none=True)
    held: Final = selected_price_entry(PythonHost(), served)
    assert held is not None
    assert held["key"] == "vertex_ai/search_api"

    _seed_vertex_search_price(monkeypatch, 0.9)
    call_prices: Final = per_call_model_info(
        "vertex-search-deployment",
        "vertex_ai",
        {
            "metadata": {
                "model_info": {"id": "vertex-search-deployment"},
                DEPLOYMENT_PRICE_ENTRY_METADATA: dict(held),
            }
        },
        "chat",
    )
    costs: Final = cost_per_token(
        model="vertex_ai/vertex-search-deployment",
        custom_llm_provider="vertex_ai",
        call_type="vector_store_search",
        response={"object": "vector_store.search_results.page", "search_query": "q", "data": []},
        requested_model_info_override=call_prices,
        override_priced_by_call_type=True,
    )

    assert costs == (pytest.approx(entered_query_price * 1.2), 0.0)
