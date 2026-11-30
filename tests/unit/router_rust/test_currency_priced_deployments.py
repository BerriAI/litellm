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


_CATALOG_TOKENS: Final = {"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06}
_DECISIONS_QUERY: Final = {**_CATALOG_TOKENS, "input_cost_per_query_decisions": 0.02}
_DEPLOYMENT_TOKENS: Final = {"input_cost_per_token": 3e-06, "output_cost_per_token": 6e-06}
_REQUEST_TOKENS: Final = {"input_cost_per_token": 9e-06, "output_cost_per_token": 9e-06}


@pytest.mark.parametrize(
    ("catalog", "deployment_prices", "request_prices", "billed"),
    [
        pytest.param(_DECISIONS_QUERY, {}, {}, 0.02, id="catalog-decisions-query"),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query_decisions": 0.0}, {}, {}, 0.0, id="free-catalog-decisions-query"
        ),
        pytest.param(_DECISIONS_QUERY, _DEPLOYMENT_TOKENS, {}, 0.006, id="deployment-tokens"),
        pytest.param(_DECISIONS_QUERY, {"input_cost_per_query": 0.05}, {}, 0.05, id="deployment-query"),
        pytest.param(_DECISIONS_QUERY, {}, _REQUEST_TOKENS, 0.0135, id="request-tokens"),
        pytest.param(_DECISIONS_QUERY, {}, {"input_cost_per_query": 0.07}, 0.07, id="request-query"),
        pytest.param({**_CATALOG_TOKENS, "input_cost_per_query": 0.02}, {}, {}, 0.002, id="catalog-plain-query"),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query": 0.02},
            {"input_cost_per_query": 0.05},
            {},
            0.05,
            id="deployment-query-over-catalog-tokens",
        ),
        pytest.param(_CATALOG_TOKENS, {"input_cost_per_query": 0.05}, {}, 0.05, id="deployment-query-only"),
        pytest.param({"input_cost_per_query": 0.02}, {}, {}, 0.02, id="catalog-query-only"),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query": 0.02},
            {**_DEPLOYMENT_TOKENS, "input_cost_per_query": 0.05},
            {},
            0.006,
            id="deployment-tokens-beside-its-query",
        ),
        pytest.param(
            _DECISIONS_QUERY,
            {},
            {**_REQUEST_TOKENS, "input_cost_per_query": 0.07},
            0.0135,
            id="request-tokens-beside-its-query",
        ),
        pytest.param(_DECISIONS_QUERY, {}, _CATALOG_TOKENS, 0.002, id="request-tokens-equal-to-inherited"),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query": 0.02},
            {},
            {"input_cost_per_query": 0.02},
            0.02,
            id="request-query-equal-to-inherited",
        ),
        pytest.param(
            _DECISIONS_QUERY,
            _DEPLOYMENT_TOKENS,
            {"input_cost_per_query": 0.07},
            0.07,
            id="request-query-over-deployment-tokens",
        ),
    ],
)
def test_a_held_decisions_call_bills_its_query_price_only_when_declared_above_its_token_prices(
    monkeypatch, catalog, deployment_prices, request_prices, billed
):
    from litellm.cost_calculator import cost_per_token
    from litellm.litellm_core_utils.per_call_pricing import held_price_model_info
    from litellm.router_rust.surface.registry import selected_price_entry

    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **catalog},
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {
                    "model": "parallel_ai/held-decider",
                    "api_key": "sk-test",
                    "cache_read_input_token_cost": 1e-07,
                    **deployment_prices,
                    "pricing_currency": "EUR",
                    "usd_per_currency_unit": "1",
                },
                "model_info": {"id": "eur-decider"},
            }
        ]
    )
    held: Final = selected_price_entry(
        PythonHost(), _served(router, "eur-decider").to_json(exclude_none=True), request_prices
    )
    assert held is not None
    call_prices: Final = held_price_model_info(
        "parallel_ai/held-decider",
        "parallel_ai",
        {
            **request_prices,
            "metadata": {"model_info": {"id": "eur-decider"}, DEPLOYMENT_PRICE_ENTRY_METADATA: dict(held)},
        },
        "chat",
        decisions_call=True,
    )

    costs: Final = cost_per_token(
        model="parallel_ai/held-decider",
        custom_llm_provider="parallel_ai",
        call_type="adecisions",
        prompt_tokens=1000,
        completion_tokens=500,
        requested_model_info_override=call_prices,
        override_priced_by_call_type=True,
    )

    assert sum(costs) == pytest.approx(billed)


def _decider(
    deployment_id: str, deployment_prices: dict[str, object], model_info_prices: dict[str, object] | None = None
) -> dict[str, object]:
    return {
        "model_name": "decider",
        "litellm_params": {
            "model": "parallel_ai/held-decider",
            "api_key": "sk-test",
            "cache_read_input_token_cost": 1e-07,
            **deployment_prices,
            "pricing_currency": "EUR",
            "usd_per_currency_unit": "1",
        },
        "model_info": {"id": deployment_id, **(model_info_prices or {})},
    }


def _shaped_deployments(router: Router, *deployment_ids: str) -> tuple[dict[str, object], ...]:
    return tuple(_served(router, deployment_id).to_json(exclude_none=True) for deployment_id in deployment_ids)


def _routed_decisions_cost(
    deployments: tuple[dict[str, object], ...],
    request_prices: dict[str, object],
    shaping: Shaping = SHAPING,
    caller_only_keys: frozenset[str] = frozenset(),
) -> float:
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.decisions import DecisionsResponse, DecisionsUsage

    kwargs: Final[dict[str, object]] = {**request_prices, "metadata": {}}
    for deployment in deployments:
        update_kwargs_with_deployment(shaping, deployment, kwargs, usage=None, caller_only_keys=caller_only_keys)
    served_params: Final = deployments[-1]["litellm_params"]
    assert isinstance(served_params, dict)
    logging_obj: Final = Logging(
        model="held-decider",
        messages=[],
        stream=False,
        call_type="adecisions",
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        litellm_call_id="held-decisions-call",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        model="held-decider",
        user="",
        optional_params={},
        litellm_params={**served_params, **kwargs},
        custom_llm_provider="parallel_ai",
    )
    response: Final = DecisionsResponse(
        model="held-decider", answers={}, usage=DecisionsUsage(input_tokens=1000, output_tokens=500)
    )
    return logging_obj.response_cost_calculator(result=response)


@pytest.mark.parametrize(
    ("catalog", "deployment_prices", "request_prices", "billed"),
    [
        pytest.param(
            _DECISIONS_QUERY,
            _DEPLOYMENT_TOKENS,
            {"input_cost_per_query": 0.07},
            0.07,
            id="request-query-over-deployment-tokens",
        ),
        pytest.param(_DECISIONS_QUERY, {}, _REQUEST_TOKENS, 0.0135, id="request-tokens"),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query": 0.02},
            {},
            {"input_cost_per_query": 0.02},
            0.02,
            id="request-query-equal-to-inherited",
        ),
        pytest.param(_DECISIONS_QUERY, {}, _CATALOG_TOKENS, 0.002, id="request-tokens-equal-to-inherited"),
        pytest.param(
            _DECISIONS_QUERY,
            {},
            {**_REQUEST_TOKENS, "input_cost_per_query": 0.07},
            0.0135,
            id="request-tokens-beside-its-query",
        ),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query": 0.02},
            {**_DEPLOYMENT_TOKENS, "input_cost_per_query": 0.05},
            {},
            0.006,
            id="deployment-tokens-beside-its-query",
        ),
    ],
)
def test_a_routed_decisions_call_bills_the_query_price_its_shaped_attempt_decided(
    monkeypatch, catalog, deployment_prices, request_prices, billed
):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **catalog},
    )
    router: Final = Router(model_list=[_decider("eur-decider", deployment_prices)])

    assert _routed_decisions_cost(_shaped_deployments(router, "eur-decider"), request_prices) == pytest.approx(billed)


def test_a_decisions_fallback_bills_the_prices_of_the_deployment_it_fell_back_to_not_the_first_ones(monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **_DECISIONS_QUERY},
    )
    router: Final = Router(
        model_list=[
            _decider("query-priced-decider", {"input_cost_per_query": 0.05}),
            _decider("token-priced-decider", _DEPLOYMENT_TOKENS),
        ]
    )

    first_attempt: Final = _routed_decisions_cost(_shaped_deployments(router, "query-priced-decider"), {})
    fallback: Final = _routed_decisions_cost(
        _shaped_deployments(router, "query-priced-decider", "token-priced-decider"), {}
    )

    assert (first_attempt, fallback) == (pytest.approx(0.05), pytest.approx(0.006))


@pytest.mark.parametrize("query_price", [0.05, 0.0], ids=["priced", "free"])
def test_a_routed_decisions_call_bills_a_query_price_the_deployment_set_in_model_info_over_catalog_rates(
    monkeypatch, query_price
):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **_DECISIONS_QUERY},
    )
    router: Final = Router(model_list=[_decider("eur-decider", {}, {"input_cost_per_query": query_price})])

    assert _routed_decisions_cost(_shaped_deployments(router, "eur-decider"), {}) == pytest.approx(query_price)


@pytest.mark.parametrize("params_query_price", [0.05, 0.0], ids=["priced", "free"])
def test_a_routed_decisions_call_bills_the_litellm_params_query_price_over_the_model_info_one(
    monkeypatch, params_query_price
):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **_DECISIONS_QUERY},
    )
    router: Final = Router(model_list=[_decider("eur-decider", {"input_cost_per_query": params_query_price})])
    (served,) = _shaped_deployments(router, "eur-decider")
    model_info: Final = served["model_info"]
    assert isinstance(model_info, dict)

    billed: Final = _routed_decisions_cost(
        ({**served, "model_info": {**model_info, "input_cost_per_query": 0.03}},), {}
    )

    assert billed == pytest.approx(params_query_price)


_FREE_TOKENS: Final = {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
_DEPLOYMENT_QUERY: Final = {"input_cost_per_query": 0.05}


@pytest.mark.parametrize(
    ("catalog", "params_prices", "model_info_prices", "billed"),
    [
        pytest.param(_DECISIONS_QUERY, {**_FREE_TOKENS, **_DEPLOYMENT_QUERY}, {}, 0.05, id="free-tokens-beside-query"),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query": 0.02},
            {**_FREE_TOKENS, **_DEPLOYMENT_QUERY},
            {},
            0.05,
            id="free-tokens-beside-query-over-catalog-plain-query",
        ),
        pytest.param(
            _CATALOG_TOKENS,
            {**_FREE_TOKENS, **_DEPLOYMENT_QUERY},
            {},
            0.05,
            id="free-tokens-beside-query-over-catalog-tokens",
        ),
        pytest.param(
            _DECISIONS_QUERY,
            {},
            {**_FREE_TOKENS, **_DEPLOYMENT_QUERY},
            0.05,
            id="free-tokens-beside-query-in-model-info",
        ),
        pytest.param(_DECISIONS_QUERY, _FREE_TOKENS, _DEPLOYMENT_QUERY, 0.05, id="free-params-tokens-model-info-query"),
        pytest.param(
            _DECISIONS_QUERY, {"input_cost_per_token": 0.0, **_DEPLOYMENT_QUERY}, {}, 0.05, id="free-input-beside-query"
        ),
        pytest.param(
            _DECISIONS_QUERY,
            {"output_cost_per_token": 0.0, **_DEPLOYMENT_QUERY},
            {},
            0.05,
            id="free-output-beside-query",
        ),
        pytest.param(
            _DECISIONS_QUERY,
            {"input_cost_per_token": 0.0, "output_cost_per_token": 6e-06, **_DEPLOYMENT_QUERY},
            {},
            0.003,
            id="priced-output-beside-query",
        ),
        pytest.param(_DECISIONS_QUERY, _FREE_TOKENS, {}, 0.0, id="free-tokens-over-catalog-decisions-query"),
        pytest.param(
            {**_CATALOG_TOKENS, "input_cost_per_query": 0.02},
            _FREE_TOKENS,
            {},
            0.0,
            id="free-tokens-over-catalog-plain-query",
        ),
        pytest.param(_DECISIONS_QUERY, {"input_cost_per_token": 0.0}, {}, 0.001, id="free-input-keeps-catalog-output"),
    ],
)
def test_a_routed_decisions_call_bills_a_deployment_query_unless_the_deployment_prices_tokens_above_zero(
    monkeypatch, catalog, params_prices, model_info_prices, billed
):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **catalog},
    )
    router: Final = Router(model_list=[_decider("eur-decider", params_prices, model_info_prices)])

    assert _routed_decisions_cost(_shaped_deployments(router, "eur-decider"), {}) == pytest.approx(billed)


def test_a_routed_decisions_call_whose_request_prices_tokens_free_bills_nothing_beside_its_query(monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **_DECISIONS_QUERY},
    )
    router: Final = Router(model_list=[_decider("eur-decider", _DEPLOYMENT_QUERY)])

    billed: Final = _routed_decisions_cost(
        _shaped_deployments(router, "eur-decider"), {**_FREE_TOKENS, "input_cost_per_query": 0.07}
    )

    assert billed == pytest.approx(0.0)


def _shaping_with_defaults(default_litellm_params: dict[str, object]) -> Shaping:
    return Shaping(
        default_litellm_params=default_litellm_params,
        timeout=None,
        explicit_timeout=None,
        request_timeout=None,
        stream_timeout=None,
        cache_responses=False,
    )


@pytest.mark.parametrize(
    ("deployment_prices", "default_prices", "request_prices", "caller_only_keys", "billed"),
    [
        pytest.param({}, _CATALOG_TOKENS, {}, frozenset(), 0.002, id="default-tokens-equal-to-catalog"),
        pytest.param({}, _DEPLOYMENT_TOKENS, {}, frozenset(), 0.006, id="default-tokens-different-from-catalog"),
        pytest.param({}, _FREE_TOKENS, {}, frozenset(), 0.0, id="free-default-tokens"),
        pytest.param({}, {"input_cost_per_token": None}, {}, frozenset(), 0.02, id="none-default"),
        pytest.param(
            {},
            _CATALOG_TOKENS,
            {"input_cost_per_query": 0.07},
            frozenset(),
            0.002,
            id="default-tokens-beside-caller-query",
        ),
        pytest.param(
            _DEPLOYMENT_TOKENS, _DEPLOYMENT_QUERY, {}, frozenset(), 0.05, id="default-query-over-deployment-tokens"
        ),
        pytest.param(
            _DEPLOYMENT_TOKENS,
            {"input_cost_per_query": 0.0},
            {},
            frozenset(),
            0.0,
            id="free-default-query-over-deployment-tokens",
        ),
        pytest.param({}, _DEPLOYMENT_TOKENS, _REQUEST_TOKENS, frozenset(), 0.0135, id="caller-tokens-over-defaults"),
        pytest.param(
            _DEPLOYMENT_TOKENS,
            _DEPLOYMENT_QUERY,
            {"input_cost_per_query": 0.07},
            frozenset(),
            0.07,
            id="caller-query-over-default-query",
        ),
        pytest.param(
            _DEPLOYMENT_TOKENS,
            _DEPLOYMENT_QUERY,
            {"input_cost_per_query": None},
            frozenset(),
            0.006,
            id="caller-none-blocks-default-query",
        ),
        pytest.param(
            _DEPLOYMENT_TOKENS,
            _DEPLOYMENT_QUERY,
            {},
            frozenset({"input_cost_per_query"}),
            0.006,
            id="caller-only-default-query",
        ),
    ],
)
def test_a_routed_decisions_call_reads_router_default_prices_as_part_of_its_request(
    monkeypatch, deployment_prices, default_prices, request_prices, caller_only_keys, billed
):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **_DECISIONS_QUERY},
    )
    router: Final = Router(model_list=[_decider("eur-decider", deployment_prices)])

    cost: Final = _routed_decisions_cost(
        _shaped_deployments(router, "eur-decider"),
        request_prices,
        _shaping_with_defaults(default_prices),
        caller_only_keys,
    )

    assert cost == pytest.approx(billed)


_PERPLEXITY_CATALOG: Final = {
    "litellm_provider": "perplexity",
    "mode": "chat",
    "input_cost_per_token": 1e-06,
    "output_cost_per_token": 2e-06,
    "citation_cost_per_token": 3e-06,
}


def _seed_perplexity_catalog(monkeypatch, catalog: dict[str, object] = _PERPLEXITY_CATALOG) -> None:
    monkeypatch.setitem(litellm.model_cost, "perplexity/sonar-held", catalog)


def _searcher(prices: dict[str, object], currency: dict[str, object] | None = None) -> dict[str, object]:
    marker: Final = {"pricing_currency": "EUR", "usd_per_currency_unit": "1"} if currency is None else currency
    return {
        "model_name": "searcher",
        "litellm_params": {
            "model": "perplexity/sonar-held",
            "api_key": "pplx-test",
            "cache_read_input_token_cost": 1e-07,
            **prices,
            **marker,
        },
        "model_info": {"id": "sonar-deployment"},
    }


def _shaped_perplexity_call(deployment: dict[str, object], request_prices: dict[str, object]):
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.per_call_pricing import per_call_model_info

    kwargs: Final[dict[str, object]] = {**request_prices, "metadata": {}}
    update_kwargs_with_deployment(SHAPING, deployment, kwargs, usage=None)
    deployment_params: Final = deployment["litellm_params"]
    assert isinstance(deployment_params, dict)
    params: Final = {**deployment_params, **kwargs}
    logging_obj: Final = Logging(
        model="sonar-held",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        litellm_call_id="held-perplexity-call",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        model="sonar-held", user="", optional_params={}, litellm_params=params, custom_llm_provider="perplexity"
    )
    logging_obj.set_per_call_pricing(per_call_model_info("sonar-held", "perplexity", params, "chat"))
    return logging_obj


def _billed_with_citations(logging_obj, citation_tokens: int = 2000) -> float:
    usage: Final = litellm.Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    setattr(usage, "citation_tokens", citation_tokens)
    response: Final = litellm.ModelResponse(
        model="sonar-held",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
        usage=usage,
    )
    return logging_obj.response_cost_calculator(result=response)


def _perplexity_deployment(router: Router) -> dict[str, object]:
    return _served(router, "sonar-deployment").to_json(exclude_none=True)


_ENTERED_PRICES: Final = {
    "input_cost_per_token": 3e-06,
    "output_cost_per_token": 6e-06,
    "citation_cost_per_token": 5e-06,
}


@pytest.mark.parametrize(
    ("deployment_prices", "currency", "request_prices", "citation_tokens", "billed"),
    [
        pytest.param({}, None, {}, 2000, 0.008, id="catalog-citation-rate"),
        pytest.param(_ENTERED_PRICES, None, {}, 2000, 0.016, id="deployment-citation-rate"),
        pytest.param(
            {"input_cost_per_token": 2.5e-06, "output_cost_per_token": 5e-06, "citation_cost_per_token": 5e-06},
            {"pricing_currency": "EUR", "usd_per_currency_unit": "1.2"},
            {},
            2000,
            0.018,
            id="eur-citation-rate",
        ),
        pytest.param(
            {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002, "citation_cost_per_token": 0.002},
            {"pricing_currency": "HUF", "usd_per_currency_unit": "0.003"},
            {},
            2000,
            0.018,
            id="huf-citation-rate",
        ),
        pytest.param(_ENTERED_PRICES, None, {}, 0, 0.006, id="no-citation-tokens"),
        pytest.param(
            {**_ENTERED_PRICES, "citation_cost_per_token": 0.0}, None, {}, 2000, 0.006, id="free-citation-rate"
        ),
        pytest.param(
            {"input_cost_per_token": 3e-06, "output_cost_per_token": 6e-06}, None, {}, 2000, 0.012, id="catalog-rate"
        ),
        pytest.param(
            _ENTERED_PRICES,
            None,
            {"input_cost_per_token": 9e-06, "output_cost_per_token": 9e-06},
            2000,
            0.0235,
            id="request-tokens-keep-held-citation-rate",
        ),
        pytest.param(_ENTERED_PRICES, None, {"citation_cost_per_token": 7e-06}, 2000, 0.02, id="request-citation-rate"),
    ],
)
def test_a_routed_perplexity_call_bills_its_citation_tokens_at_the_held_rate(
    monkeypatch, deployment_prices, currency, request_prices, citation_tokens, billed
):
    _seed_perplexity_catalog(monkeypatch)
    router: Final = Router(model_list=[_searcher(deployment_prices, currency)])

    logging_obj: Final = _shaped_perplexity_call(_perplexity_deployment(router), request_prices)

    assert _billed_with_citations(logging_obj, citation_tokens) == pytest.approx(billed)


def test_a_perplexity_deployment_without_a_citation_rate_bills_its_tokens_only(monkeypatch):
    _seed_perplexity_catalog(
        monkeypatch, {key: value for key, value in _PERPLEXITY_CATALOG.items() if key != "citation_cost_per_token"}
    )
    router: Final = Router(model_list=[_searcher({})])

    logging_obj: Final = _shaped_perplexity_call(_perplexity_deployment(router), {})

    assert _billed_with_citations(logging_obj) == pytest.approx(0.002)


def test_a_perplexity_call_keeps_its_held_citation_rate_across_a_deployment_edit_and_the_next_call_reads_the_new_one(
    monkeypatch,
):
    _seed_perplexity_catalog(monkeypatch)
    router: Final = Router(model_list=[_searcher(_ENTERED_PRICES)])
    in_flight: Final = _shaped_perplexity_call(_perplexity_deployment(router), {})

    router.apply(ChangeSet(upsert=[Deployment(**_searcher({**_ENTERED_PRICES, "citation_cost_per_token": 5e-05}))]))
    next_call: Final = _shaped_perplexity_call(_perplexity_deployment(router), {})

    assert (_billed_with_citations(in_flight), _billed_with_citations(next_call)) == (
        pytest.approx(0.016),
        pytest.approx(0.106),
    )


@pytest.mark.parametrize(
    ("request_prices", "billed"),
    [({}, 0.008), ({"input_cost_per_token": 9e-06, "output_cost_per_token": 9e-06}, 0.0135)],
    ids=["catalog-meter", "request-override-generic"],
)
def test_an_unmarked_perplexity_deployment_keeps_its_legacy_pricing(monkeypatch, request_prices, billed):
    _seed_perplexity_catalog(monkeypatch)
    router: Final = Router(
        model_list=[
            {
                "model_name": "searcher",
                "litellm_params": {"model": "perplexity/sonar-held", "api_key": "pplx-test"},
                "model_info": {"id": "sonar-deployment"},
            }
        ]
    )

    logging_obj: Final = _shaped_perplexity_call(_perplexity_deployment(router), request_prices)

    assert _billed_with_citations(logging_obj) == pytest.approx(billed)


def test_a_routed_perplexity_call_bills_its_searches_at_the_held_deployment_rate(monkeypatch):
    from litellm.types.utils import PromptTokensDetailsWrapper

    _seed_perplexity_catalog(monkeypatch)
    router: Final = Router(
        model_list=[
            _searcher(
                {"input_cost_per_token": 3e-06, "output_cost_per_token": 6e-06, "search_queries_cost_per_query": 0.02}
            )
        ]
    )
    logging_obj: Final = _shaped_perplexity_call(_perplexity_deployment(router), {})
    response: Final = litellm.ModelResponse(
        model="sonar-held",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
        usage=litellm.Usage(
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
            prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=3),
        ),
    )

    assert logging_obj.response_cost_calculator(result=response) == pytest.approx(0.003 + 0.003 + 3 * 0.02)


_ALL_DAY_OFF_PEAK: Final = {"hours_utc": "00:00-00:00", "input_cost_per_token": 5e-07, "output_cost_per_token": 1e-06}
_OFF_PEAK_CATALOG: Final = {
    "litellm_provider": "openai",
    "mode": "chat",
    "input_cost_per_token": 1e-06,
    "output_cost_per_token": 2e-06,
    "off_peak_pricing": {**_ALL_DAY_OFF_PEAK, "cache_read_input_token_cost": 3e-08},
}
_TIERED_CATALOG: Final = {
    "litellm_provider": "openai",
    "mode": "chat",
    "input_cost_per_token": 1e-06,
    "output_cost_per_token": 2e-06,
    "tiered_pricing": [{"range": [0, 1000000], "input_cost_per_token": 1e-05, "output_cost_per_token": 2e-05}],
}


def _chat_deployment(params_prices: dict[str, object], model_info_prices: dict[str, object]) -> dict[str, object]:
    return {
        "model_name": "held-chat",
        "litellm_params": {
            "model": "openai/held-chat",
            "api_key": "sk-test",
            **params_prices,
            "pricing_currency": "EUR",
            "usd_per_currency_unit": "1",
        },
        "model_info": {"id": "chat-deployment", **model_info_prices},
    }


def _shaped_chat_bill(router: Router, cached_tokens: int = 0) -> float:
    from litellm.types.utils import PromptTokensDetailsWrapper

    logging_obj: Final = _shaped_logging(router, ("chat-deployment",), {"metadata": {}})
    response: Final = litellm.ModelResponse(
        model="held-chat",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
        usage=litellm.Usage(
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
        ),
    )
    return logging_obj.response_cost_calculator(result=response)


@pytest.mark.parametrize(
    ("catalog", "params_prices", "model_info_prices", "cached_tokens", "billed"),
    [
        pytest.param(_OFF_PEAK_CATALOG, _DEPLOYMENT_TOKENS, {}, 0, 0.006, id="off-peak-under-flat-rates"),
        pytest.param(_OFF_PEAK_CATALOG, _CATALOG_TOKENS, {}, 0, 0.002, id="off-peak-under-catalog-equal-rates"),
        pytest.param(_OFF_PEAK_CATALOG, _FREE_TOKENS, {}, 0, 0.0, id="off-peak-under-free-rates"),
        pytest.param(
            _OFF_PEAK_CATALOG, {"input_cost_per_token": 3e-06}, {}, 0, 0.0035, id="off-peak-output-under-input-only"
        ),
        pytest.param(
            _OFF_PEAK_CATALOG, {"output_cost_per_token": 6e-06}, {}, 0, 0.0035, id="off-peak-input-under-output-only"
        ),
        pytest.param(
            _OFF_PEAK_CATALOG,
            {"cache_read_input_token_cost": 1e-06},
            {},
            400,
            600 * 5e-07 + 400 * 1e-06 + 500 * 1e-06,
            id="off-peak-under-cache-only",
        ),
        pytest.param(
            _OFF_PEAK_CATALOG,
            {**_DEPLOYMENT_TOKENS, "cache_read_input_token_cost": 1e-06},
            {},
            400,
            600 * 3e-06 + 400 * 1e-06 + 500 * 6e-06,
            id="off-peak-under-flat-and-cache-rates",
        ),
        pytest.param(
            _OFF_PEAK_CATALOG,
            _DEPLOYMENT_TOKENS,
            {
                "off_peak_pricing": {
                    "hours_utc": "00:00-00:00",
                    "input_cost_per_token": 2e-07,
                    "output_cost_per_token": 4e-07,
                }
            },
            0,
            1000 * 2e-07 + 500 * 4e-07,
            id="own-off-peak-block",
        ),
        pytest.param(_TIERED_CATALOG, _DEPLOYMENT_TOKENS, {}, 0, 0.006, id="tiers-under-flat-rates"),
        pytest.param(_TIERED_CATALOG, _FREE_TOKENS, {}, 0, 0.0, id="tiers-under-free-rates"),
        pytest.param(_TIERED_CATALOG, {"input_cost_per_token": 3e-06}, {}, 0, 0.013, id="tier-output-under-input-only"),
        pytest.param(
            _TIERED_CATALOG,
            {
                **_DEPLOYMENT_TOKENS,
                "tiered_pricing": [
                    {"range": [0, 1000000], "input_cost_per_token": 3e-05, "output_cost_per_token": 6e-05}
                ],
            },
            {},
            0,
            0.06,
            id="own-tiers",
        ),
    ],
)
def test_held_prices_apply_configured_rates_inside_inherited_catalog_tables_and_keep_their_schedule_elsewhere(
    monkeypatch, catalog, params_prices, model_info_prices, cached_tokens, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", catalog)
    router: Final = Router(model_list=[_chat_deployment(params_prices, model_info_prices)])

    assert _shaped_chat_bill(router, cached_tokens) == pytest.approx(billed)


def test_a_call_keeps_the_configured_rate_held_inside_a_catalog_table_across_a_deployment_edit(monkeypatch):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _OFF_PEAK_CATALOG)
    router: Final = Router(model_list=[_chat_deployment({"input_cost_per_token": 3e-06}, {})])
    in_flight: Final = _shaped_logging(router, ("chat-deployment",), {"metadata": {}})

    router.apply(ChangeSet(upsert=[Deployment(**_chat_deployment({"input_cost_per_token": 9e-06}, {}))]))
    next_call: Final = _shaped_logging(router, ("chat-deployment",), {"metadata": {}})

    assert (_billed(in_flight, 1000, 500), _billed(next_call, 1000, 500)) == (
        pytest.approx(0.0035),
        pytest.approx(0.0095),
    )


@pytest.mark.parametrize(
    ("deployment_prices", "billed"),
    [
        pytest.param({"input_cost_per_token": 3e-06, "output_cost_per_token": 6e-06}, 0.006, id="flat-rates"),
        pytest.param({"input_cost_per_token": 3e-06}, 0.0035, id="input-only"),
    ],
)
def test_a_routed_perplexity_call_applies_configured_rates_inside_the_catalog_off_peak_block(
    monkeypatch, deployment_prices, billed
):
    _seed_perplexity_catalog(monkeypatch, {**_PERPLEXITY_CATALOG, "off_peak_pricing": _ALL_DAY_OFF_PEAK})
    router: Final = Router(model_list=[_searcher(deployment_prices)])

    logging_obj: Final = _shaped_perplexity_call(_perplexity_deployment(router), {})

    assert _billed_with_citations(logging_obj, 0) == pytest.approx(billed)


def _routed_chat_bill(
    router: Router,
    request_prices: dict[str, object],
    shaping: Shaping = SHAPING,
    prompt_tokens: int = 1000,
    cached_tokens: int = 0,
    service_tier: str | None = None,
    deployment_ids: tuple[str, ...] = ("chat-deployment",),
) -> float:
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.per_call_pricing import per_call_model_info
    from litellm.types.utils import PromptTokensDetailsWrapper

    served: Final = _served(router, deployment_ids[-1])
    kwargs: Final[dict[str, object]] = {**request_prices, "metadata": {}}
    for deployment_id in deployment_ids:
        shaped = _served(router, deployment_id).to_json(exclude_none=True)
        update_kwargs_with_deployment(shaping, shaped, kwargs, usage=None)
    params: Final = {**served.litellm_params.model_dump(exclude_none=True), **kwargs}
    logging_obj: Final = Logging(
        model="held-chat",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        litellm_call_id="held-chat-call",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        model="held-chat",
        user="",
        optional_params={} if service_tier is None else {"service_tier": service_tier},
        litellm_params=params,
        custom_llm_provider="openai",
    )
    logging_obj.set_per_call_pricing(per_call_model_info("held-chat", "openai", params, "chat"))
    response: Final = litellm.ModelResponse(
        model="held-chat",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
        usage=litellm.Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=500,
            total_tokens=prompt_tokens + 500,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
        ),
    )
    return logging_obj.response_cost_calculator(result=response)


_THRESHOLD_CATALOG: Final = {
    "litellm_provider": "openai",
    "mode": "chat",
    "input_cost_per_token": 1e-06,
    "output_cost_per_token": 2e-06,
    "input_cost_per_token_above_200k_tokens": 1e-05,
    "output_cost_per_token_above_200k_tokens": 2e-05,
}


@pytest.mark.parametrize(
    ("params_prices", "prompt_tokens", "billed"),
    [
        pytest.param(_DEPLOYMENT_TOKENS, 250000, 250000 * 3e-06 + 500 * 6e-06, id="flat-rates-above-the-threshold"),
        pytest.param(_DEPLOYMENT_TOKENS, 1000, 0.006, id="flat-rates-below-the-threshold"),
        pytest.param(_FREE_TOKENS, 250000, 0.0, id="free-rates-above-the-threshold"),
        pytest.param(
            {"input_cost_per_token": 3e-06},
            250000,
            250000 * 3e-06 + 500 * 2e-05,
            id="catalog-threshold-for-the-unset-direction",
        ),
        pytest.param(
            {
                **_DEPLOYMENT_TOKENS,
                "input_cost_per_token_above_200k_tokens": 3e-05,
                "output_cost_per_token_above_200k_tokens": 6e-05,
            },
            250000,
            250000 * 3e-05 + 500 * 6e-05,
            id="own-threshold-rates",
        ),
    ],
)
def test_held_prices_drop_a_catalog_threshold_rate_only_for_the_rates_the_deployment_sets(
    monkeypatch, params_prices, prompt_tokens, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _THRESHOLD_CATALOG)
    router: Final = Router(model_list=[_chat_deployment(params_prices, {})])

    assert _routed_chat_bill(router, {}, prompt_tokens=prompt_tokens) == pytest.approx(billed)


@pytest.mark.parametrize(
    ("catalog", "params_prices", "request_prices", "default_prices", "billed"),
    [
        pytest.param(_OFF_PEAK_CATALOG, _DEPLOYMENT_TOKENS, _REQUEST_TOKENS, {}, 0.0135, id="request-tokens"),
        pytest.param(_OFF_PEAK_CATALOG, _DEPLOYMENT_TOKENS, _FREE_TOKENS, {}, 0.0, id="free-request-tokens"),
        pytest.param(
            _OFF_PEAK_CATALOG, _DEPLOYMENT_TOKENS, _DEPLOYMENT_TOKENS, {}, 0.006, id="request-tokens-equal-to-held"
        ),
        pytest.param(
            _OFF_PEAK_CATALOG,
            _DEPLOYMENT_TOKENS,
            {"input_cost_per_token": 9e-06},
            {},
            1000 * 9e-06 + 500 * 6e-06,
            id="request-input-keeps-held-output",
        ),
        pytest.param(
            _TIERED_CATALOG,
            {"cache_read_input_token_cost": 1e-06},
            _CATALOG_TOKENS,
            {},
            0.002,
            id="request-tokens-equal-to-catalog-base-over-catalog-tiers",
        ),
        pytest.param(
            _OFF_PEAK_CATALOG, _DEPLOYMENT_TOKENS, {}, _REQUEST_TOKENS, 0.0135, id="default-tokens-as-request"
        ),
        pytest.param(
            _TIERED_CATALOG,
            {
                **_DEPLOYMENT_TOKENS,
                "tiered_pricing": [
                    {"range": [0, 1000000], "input_cost_per_token": 3e-05, "output_cost_per_token": 6e-05}
                ],
            },
            _REQUEST_TOKENS,
            {},
            0.0135,
            id="request-tokens-over-own-tiers",
        ),
    ],
)
def test_request_prices_outrank_the_conditional_tables_of_held_prices(
    monkeypatch, catalog, params_prices, request_prices, default_prices, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", catalog)
    router: Final = Router(model_list=[_chat_deployment(params_prices, {})])

    cost: Final = _routed_chat_bill(router, request_prices, _shaping_with_defaults(default_prices))

    assert cost == pytest.approx(billed)


def _service_tier_catalog(tier: str) -> dict[str, object]:
    return {
        "litellm_provider": "openai",
        "mode": "chat",
        **_CATALOG_TOKENS,
        f"input_cost_per_token_{tier}": 2e-06,
        f"output_cost_per_token_{tier}": 4e-06,
        "input_cost_per_token_above_272k_tokens": 1e-05,
        "output_cost_per_token_above_272k_tokens": 2e-05,
        f"input_cost_per_token_above_272k_tokens_{tier}": 2e-05,
        f"output_cost_per_token_above_272k_tokens_{tier}": 4e-05,
    }


def _tier_prices(tier: str, input_rate: float, output_rate: float) -> dict[str, object]:
    return {f"input_cost_per_token_{tier}": input_rate, f"output_cost_per_token_{tier}": output_rate}


@pytest.mark.parametrize(
    ("requested_tier", "tier"),
    [("priority", "priority"), ("fast", "priority"), ("flex", "flex"), ("ultrafast", "ultrafast")],
)
@pytest.mark.parametrize(
    ("deployment_prices", "in_model_info", "prompt_tokens", "billed"),
    [
        pytest.param({"tier": (5e-06, 1e-05)}, False, 300000, 300000 * 5e-06 + 500 * 1e-05, id="tier-base-only"),
        pytest.param(
            {"tier": (5e-06, 1e-05)}, True, 300000, 300000 * 5e-06 + 500 * 1e-05, id="tier-base-only-in-model-info"
        ),
        pytest.param({"tier": (0.0, 0.0)}, False, 300000, 0.0, id="free-tier-base"),
        pytest.param({"tier": (5e-06, 1e-05)}, False, 1000, 1000 * 5e-06 + 500 * 1e-05, id="below-the-threshold"),
        pytest.param(
            {"tier": (5e-06, 1e-05), "flat": _DEPLOYMENT_TOKENS},
            False,
            300000,
            300000 * 2e-05 + 500 * 4e-05,
            id="beside-ordinary-flat-rates-keeps-the-inherited-tier-threshold",
        ),
        pytest.param(
            {"tier": (5e-06, 1e-05), "threshold": (7e-05, 1.4e-04)},
            False,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="own-tier-threshold",
        ),
    ],
)
def test_held_prices_drop_a_catalog_service_tier_threshold_for_the_service_tier_rate_the_deployment_sets(
    monkeypatch, requested_tier, tier, deployment_prices, in_model_info, prompt_tokens, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog(tier))
    tier_rates: Final = _tier_prices(tier, *deployment_prices["tier"])
    threshold: Final = deployment_prices.get("threshold")
    own_threshold: Final = (
        {}
        if threshold is None
        else {
            f"input_cost_per_token_above_272k_tokens_{tier}": threshold[0],
            f"output_cost_per_token_above_272k_tokens_{tier}": threshold[1],
        }
    )
    configured: Final = {**deployment_prices.get("flat", {}), **tier_rates, **own_threshold}
    deployment: Final = (
        _chat_deployment({"cache_read_input_token_cost": 1e-07}, configured)
        if in_model_info
        else _chat_deployment(configured, {})
    )
    router: Final = Router(model_list=[deployment])

    cost: Final = _routed_chat_bill(router, {}, prompt_tokens=prompt_tokens, service_tier=requested_tier)

    assert cost == pytest.approx(billed)


def test_held_prices_drop_the_catalog_threshold_for_ordinary_rates_on_the_standard_tier(monkeypatch):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog("priority"))
    router: Final = Router(model_list=[_chat_deployment(_DEPLOYMENT_TOKENS, {})])

    assert _routed_chat_bill(router, {}, prompt_tokens=300000) == pytest.approx(300000 * 3e-06 + 500 * 6e-06)


_IGNORED_OFF_PEAK: Final = {
    "off_peak_pricing": {"hours_utc": "00:00-00:00", "input_cost_per_token": 1e-08, "output_cost_per_token": 1e-08}
}


@pytest.mark.parametrize("ignored_extra", [{}, _IGNORED_OFF_PEAK], ids=["omitted", "litellm-params-off-peak"])
def test_an_off_peak_block_in_litellm_params_is_ignored_and_does_not_stop_the_flat_rates_applying(
    monkeypatch, ignored_extra
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _OFF_PEAK_CATALOG)
    router: Final = Router(model_list=[_chat_deployment({**_DEPLOYMENT_TOKENS, **ignored_extra}, {})])

    assert _routed_chat_bill(router, {}) == pytest.approx(0.006)


@pytest.mark.parametrize("ignored_extra", [{}, _IGNORED_OFF_PEAK], ids=["omitted", "request-off-peak"])
def test_an_off_peak_block_in_the_request_is_ignored_and_does_not_stop_the_request_rates_applying(
    monkeypatch, ignored_extra
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _OFF_PEAK_CATALOG)
    router: Final = Router(model_list=[_chat_deployment(_DEPLOYMENT_TOKENS, {})])

    assert _routed_chat_bill(router, {**_REQUEST_TOKENS, **ignored_extra}) == pytest.approx(0.0135)


_OWN_PLAIN_THRESHOLD: Final = {
    "input_cost_per_token_above_272k_tokens": 7e-05,
    "output_cost_per_token_above_272k_tokens": 1.4e-04,
}
_PRIORITY_BASE: Final = {"input_cost_per_token_priority": 5e-06, "output_cost_per_token_priority": 1e-05}


def _catalog_without_tier_thresholds() -> dict[str, object]:
    return {
        key: value for key, value in _service_tier_catalog("priority").items() if not key.endswith("_tokens_priority")
    }


@pytest.mark.parametrize("requested_tier", ["priority", "fast"])
@pytest.mark.parametrize("in_model_info", [False, True], ids=["litellm-params", "model-info"])
@pytest.mark.parametrize(
    ("catalog", "configured", "service_tier_used", "prompt_tokens", "billed"),
    [
        pytest.param(
            _service_tier_catalog("priority"),
            {**_PRIORITY_BASE, **_OWN_PLAIN_THRESHOLD},
            True,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="tier-rate-beside-own-plain-threshold",
        ),
        pytest.param(
            _catalog_without_tier_thresholds(),
            {**_PRIORITY_BASE, **_OWN_PLAIN_THRESHOLD},
            True,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="tier-rate-beside-own-plain-threshold-over-catalog-plain-threshold-only",
        ),
        pytest.param(
            _service_tier_catalog("priority"),
            _OWN_PLAIN_THRESHOLD,
            True,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="own-plain-threshold-over-catalog-tier-threshold",
        ),
        pytest.param(
            _service_tier_catalog("priority"),
            {
                **_PRIORITY_BASE,
                "input_cost_per_token_above_272k_tokens": 0.0,
                "output_cost_per_token_above_272k_tokens": 0.0,
            },
            True,
            300000,
            0.0,
            id="free-own-plain-threshold",
        ),
        pytest.param(
            _service_tier_catalog("priority"),
            {**_DEPLOYMENT_TOKENS, **_OWN_PLAIN_THRESHOLD},
            True,
            300000,
            300000 * 2e-05 + 500 * 4e-05,
            id="own-plain-threshold-beside-flat-rates-keeps-the-inherited-tier-threshold",
        ),
        pytest.param(
            _service_tier_catalog("priority"),
            {
                **_PRIORITY_BASE,
                **_OWN_PLAIN_THRESHOLD,
                "input_cost_per_token_above_272k_tokens_priority": 9e-05,
                "output_cost_per_token_above_272k_tokens_priority": 1.8e-04,
            },
            True,
            300000,
            300000 * 9e-05 + 500 * 1.8e-04,
            id="own-tier-threshold-over-own-plain-threshold",
        ),
        pytest.param(
            _service_tier_catalog("priority"),
            _OWN_PLAIN_THRESHOLD,
            False,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="own-plain-threshold-on-the-standard-tier",
        ),
        pytest.param(
            _service_tier_catalog("priority"),
            _OWN_PLAIN_THRESHOLD,
            True,
            1000,
            1000 * 2e-06 + 500 * 4e-06,
            id="below-own-plain-threshold-keeps-the-catalog-tier-rate",
        ),
    ],
)
def test_held_prices_keep_the_threshold_rates_a_deployment_saved_above_the_catalog_tier_thresholds(
    monkeypatch, requested_tier, in_model_info, catalog, configured, service_tier_used, prompt_tokens, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", catalog)
    deployment: Final = (
        _chat_deployment({"cache_read_input_token_cost": 1e-07}, configured)
        if in_model_info
        else _chat_deployment(configured, {})
    )
    router: Final = Router(model_list=[deployment])

    cost: Final = _routed_chat_bill(
        router, {}, prompt_tokens=prompt_tokens, service_tier=requested_tier if service_tier_used else None
    )

    assert cost == pytest.approx(billed)


_OWN_128K_PLAIN_THRESHOLD: Final = {
    "input_cost_per_token_above_128k_tokens": 7e-05,
    "output_cost_per_token_above_128k_tokens": 1.4e-04,
}


@pytest.mark.parametrize("requested_tier", ["priority", "fast"])
@pytest.mark.parametrize("in_model_info", [False, True], ids=["litellm-params", "model-info"])
@pytest.mark.parametrize(
    ("configured", "service_tier_used", "prompt_tokens", "billed"),
    [
        pytest.param(
            _OWN_128K_PLAIN_THRESHOLD, True, 200000, 200000 * 7e-05 + 500 * 1.4e-04, id="between-own-and-catalog-count"
        ),
        pytest.param(
            _OWN_128K_PLAIN_THRESHOLD,
            True,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="own-plain-threshold-past-the-catalog-count",
        ),
        pytest.param(
            {**_PRIORITY_BASE, **_OWN_128K_PLAIN_THRESHOLD},
            True,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="tier-rate-and-own-plain-threshold-past-the-catalog-count",
        ),
        pytest.param(
            _OWN_128K_PLAIN_THRESHOLD,
            False,
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="own-plain-threshold-past-the-catalog-count-on-the-standard-tier",
        ),
        pytest.param(
            {
                "input_cost_per_token_above_200k_tokens_priority": 9e-05,
                "output_cost_per_token_above_200k_tokens_priority": 1.8e-04,
            },
            True,
            300000,
            300000 * 9e-05 + 500 * 1.8e-04,
            id="own-tier-threshold-past-the-catalog-count",
        ),
        pytest.param(
            {
                **_OWN_128K_PLAIN_THRESHOLD,
                "input_cost_per_token_above_200k_tokens": 8e-05,
                "output_cost_per_token_above_200k_tokens": 1.6e-04,
            },
            True,
            300000,
            300000 * 8e-05 + 500 * 1.6e-04,
            id="largest-own-count-below-the-catalog-count",
        ),
        pytest.param(
            {"input_cost_per_token_above_128k_tokens": 0.0, "output_cost_per_token_above_128k_tokens": 0.0},
            True,
            300000,
            0.0,
            id="free-own-plain-threshold-past-the-catalog-count",
        ),
        pytest.param(
            _OWN_128K_PLAIN_THRESHOLD,
            True,
            100000,
            100000 * 2e-06 + 500 * 4e-06,
            id="below-the-first-own-count-keeps-the-catalog-tier-rate",
        ),
        pytest.param(
            {**_DEPLOYMENT_TOKENS, **_PRIORITY_BASE, **_OWN_128K_PLAIN_THRESHOLD},
            True,
            300000,
            300000 * 2e-05 + 500 * 4e-05,
            id="beside-flat-rates-keeps-the-inherited-tier-threshold",
        ),
    ],
)
def test_held_prices_apply_a_saved_threshold_past_larger_inherited_catalog_thresholds(
    monkeypatch, requested_tier, in_model_info, configured, service_tier_used, prompt_tokens, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog("priority"))
    deployment: Final = (
        _chat_deployment({"cache_read_input_token_cost": 1e-07}, configured)
        if in_model_info
        else _chat_deployment(configured, {})
    )
    router: Final = Router(model_list=[deployment])

    cost: Final = _routed_chat_bill(
        router, {}, prompt_tokens=prompt_tokens, service_tier=requested_tier if service_tier_used else None
    )

    assert cost == pytest.approx(billed)


def _catalog_without_thresholds() -> dict[str, object]:
    return {key: value for key, value in _service_tier_catalog("priority").items() if "_above_" not in key}


@pytest.mark.parametrize("requested_tier", ["priority", "fast"])
@pytest.mark.parametrize(
    ("configured", "prompt_tokens", "billed"),
    [
        pytest.param(
            _OWN_128K_PLAIN_THRESHOLD, 200001, 200001 * 7e-05 + 500 * 1.4e-04, id="own-threshold-just-past-200k"
        ),
        pytest.param(
            _OWN_128K_PLAIN_THRESHOLD, 200000, 200000 * 7e-05 + 500 * 1.4e-04, id="own-threshold-at-exactly-200k"
        ),
        pytest.param(
            {**_PRIORITY_BASE, **_OWN_128K_PLAIN_THRESHOLD},
            300000,
            300000 * 7e-05 + 500 * 1.4e-04,
            id="tier-rate-and-own-threshold",
        ),
        pytest.param(_PRIORITY_BASE, 300000, 300000 * 5e-06 + 500 * 1e-05, id="tier-rate-only"),
        pytest.param(
            {"input_cost_per_token_above_128k_tokens": 0.0, "output_cost_per_token_above_128k_tokens": 0.0},
            300000,
            0.0,
            id="free-own-threshold",
        ),
    ],
)
def test_held_prices_keep_a_saved_threshold_when_the_catalog_has_no_threshold_rates(
    monkeypatch, requested_tier, configured, prompt_tokens, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _catalog_without_thresholds())
    router: Final = Router(model_list=[_chat_deployment(configured, {})])

    cost: Final = _routed_chat_bill(router, {}, prompt_tokens=prompt_tokens, service_tier=requested_tier)

    assert cost == pytest.approx(billed)


@pytest.mark.parametrize(
    ("requested_tier", "tier"),
    [("priority", "priority"), ("fast", "priority"), ("flex", "flex"), ("ultrafast", "ultrafast")],
)
@pytest.mark.parametrize(
    ("request_prices", "default_prices", "billed"),
    [
        pytest.param({"tier": (9e-06, 9e-06)}, {}, 300000 * 9e-06 + 500 * 9e-06, id="request-tier-rate"),
        pytest.param({}, {"tier": (9e-06, 9e-06)}, 300000 * 9e-06 + 500 * 9e-06, id="default-tier-rate"),
        pytest.param({"input": 9e-06}, {}, 300000 * 9e-06 + 500 * 1e-05, id="request-input-tier-rate-only"),
        pytest.param({"tier": (0.0, 0.0)}, {}, 0.0, id="free-request-tier-rate"),
        pytest.param({"tier": (5e-06, 1e-05)}, {}, 300000 * 5e-06 + 500 * 1e-05, id="request-tier-rate-equal-to-held"),
    ],
)
def test_request_service_tier_rates_outrank_the_threshold_rates_held_for_the_deployment(
    monkeypatch, requested_tier, tier, request_prices, default_prices, billed
):
    def tier_rates(prices: dict[str, object]) -> dict[str, object]:
        if "input" in prices:
            return {f"input_cost_per_token_{tier}": prices["input"]}
        return {} if "tier" not in prices else _tier_prices(tier, *prices["tier"])

    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog(tier))
    router: Final = Router(model_list=[_chat_deployment(_tier_prices(tier, 5e-06, 1e-05), {})])

    cost: Final = _routed_chat_bill(
        router,
        tier_rates(request_prices),
        _shaping_with_defaults(tier_rates(default_prices)),
        prompt_tokens=300000,
        service_tier=requested_tier,
    )

    assert cost == pytest.approx(billed)


def test_an_ignored_litellm_params_off_peak_block_beside_a_model_info_one_bills_the_model_info_block(monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "held-chat",
        {"litellm_provider": "openai", "mode": "chat", **_CATALOG_TOKENS},
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "held-chat",
                "litellm_params": {
                    "model": "openai/held-chat",
                    "api_key": "sk-test",
                    "input_cost_per_token": 1.5e-06,
                    "output_cost_per_token": 3e-06,
                    **_IGNORED_OFF_PEAK,
                    "pricing_currency": "EUR",
                    "usd_per_currency_unit": "2",
                },
                "model_info": {
                    "id": "chat-deployment",
                    "off_peak_pricing": {
                        "hours_utc": "00:00-00:00",
                        "input_cost_per_token": 2e-06,
                        "output_cost_per_token": 4e-06,
                    },
                },
            }
        ]
    )

    assert _routed_chat_bill(router, {}) == pytest.approx(1000 * 4e-06 + 500 * 8e-06)


_OWN_272K_PRIORITY_THRESHOLD: Final = {
    "input_cost_per_token_above_272k_tokens_priority": 7e-05,
    "output_cost_per_token_above_272k_tokens_priority": 1.4e-04,
}
_REQUEST_200K_THRESHOLD: Final = {
    "input_cost_per_token_above_200k_tokens": 8e-05,
    "output_cost_per_token_above_200k_tokens": 1.6e-04,
}


@pytest.mark.parametrize("requested_tier", ["priority", "fast"])
@pytest.mark.parametrize(
    ("deployment_prices", "request_prices", "billed"),
    [
        pytest.param(
            {**_PRIORITY_BASE, **_OWN_272K_PRIORITY_THRESHOLD},
            {"input_cost_per_token_priority": 9e-06, "output_cost_per_token_priority": 9e-06},
            300000 * 9e-06 + 500 * 9e-06,
            id="request-tier-rate-over-own-tier-threshold",
        ),
        pytest.param(
            {**_PRIORITY_BASE, **_OWN_272K_PRIORITY_THRESHOLD},
            {"input_cost_per_token_priority": 0.0, "output_cost_per_token_priority": 0.0},
            0.0,
            id="free-request-tier-rate-over-own-tier-threshold",
        ),
        pytest.param(
            {**_PRIORITY_BASE, **_OWN_272K_PRIORITY_THRESHOLD},
            {"input_cost_per_token_priority": 9e-06},
            300000 * 9e-06 + 500 * 1.4e-04,
            id="request-input-tier-rate-keeps-own-output-threshold",
        ),
        pytest.param(
            _PRIORITY_BASE,
            _REQUEST_200K_THRESHOLD,
            300000 * 8e-05 + 500 * 1.6e-04,
            id="request-threshold-over-a-higher-held-count",
        ),
        pytest.param(
            _PRIORITY_BASE,
            {"input_cost_per_token_above_200k_tokens": 0.0, "output_cost_per_token_above_200k_tokens": 0.0},
            0.0,
            id="free-request-threshold-over-a-higher-held-count",
        ),
        pytest.param(
            _PRIORITY_BASE,
            {"input_cost_per_token_above_200k_tokens": 8e-05},
            300000 * 8e-05 + 500 * 1e-05,
            id="request-input-threshold-keeps-held-output",
        ),
    ],
)
def test_request_rates_outrank_saved_and_inherited_threshold_rates_of_held_prices(
    monkeypatch, requested_tier, deployment_prices, request_prices, billed
):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog("priority"))
    router: Final = Router(model_list=[_chat_deployment(deployment_prices, {})])

    cost: Final = _routed_chat_bill(router, request_prices, prompt_tokens=300000, service_tier=requested_tier)

    assert cost == pytest.approx(billed)


@pytest.mark.parametrize("unknown_count", ["1", "1k"])
@pytest.mark.parametrize(
    ("deployment_prices", "requested_tier", "billed"),
    [
        pytest.param(
            {"cache_read_input_token_cost": 1e-07}, None, 300000 * 1e-05 + 500 * 2e-05, id="cache-only-standard-tier"
        ),
        pytest.param(
            {"cache_read_input_token_cost": 1e-07}, "priority", 300000 * 2e-05 + 500 * 4e-05, id="cache-only-priority"
        ),
        pytest.param(_DEPLOYMENT_TOKENS, None, 300000 * 3e-06 + 500 * 6e-06, id="flat-rates-standard-tier"),
        pytest.param(_DEPLOYMENT_TOKENS, "priority", 300000 * 2e-05 + 500 * 4e-05, id="flat-rates-priority"),
    ],
)
def test_an_unknown_threshold_spelling_an_unauthorized_request_keeps_prices_nothing(
    monkeypatch, unknown_count, deployment_prices, requested_tier, billed
):
    from litellm.proxy.litellm_pre_call_utils import _strip_client_pricing_overrides

    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog("priority"))
    router: Final = Router(model_list=[_chat_deployment(deployment_prices, {})])
    unknown: Final = {
        f"input_cost_per_token_above_{unknown_count}_tokens": 0.0,
        f"output_cost_per_token_above_{unknown_count}_tokens": 0.0,
    }
    request: Final[dict[str, object]] = {**unknown, "input_cost_per_token_above_272k_tokens": 0.0}

    _strip_client_pricing_overrides(request)

    assert request == unknown
    cost: Final = _routed_chat_bill(router, request, prompt_tokens=300000, service_tier=requested_tier)
    assert cost == pytest.approx(billed)


def _priority_deployment(
    deployment_id: str, entered: dict[str, object], currency: str, rate: str, in_model_info: bool
) -> dict[str, object]:
    marker: Final = {"pricing_currency": currency, "usd_per_currency_unit": rate}
    return {
        "model_name": "held-chat",
        "litellm_params": {
            "model": "openai/held-chat",
            "api_key": "sk-test",
            **({"cache_read_input_token_cost": 1e-07} if in_model_info else entered),
            **marker,
        },
        "model_info": {"id": deployment_id, **(entered if in_model_info else {})},
    }


_PRIORITY_PRICES_ENTERED: Final = {
    "EUR": ("2", 2.5e-06, 5e-06, 3.5e-05, 7e-05),
    "HUF": ("0.001", 0.005, 0.01, 0.07, 0.14),
}


@pytest.mark.parametrize("requested_tier", ["priority", "fast"])
@pytest.mark.parametrize("in_model_info", [False, True], ids=["litellm-params", "model-info"])
@pytest.mark.parametrize("currency", ["EUR", "HUF"])
@pytest.mark.parametrize(
    ("request_prices", "billed"),
    [
        pytest.param(
            {"input_cost_per_token_priority": 9e-06, "output_cost_per_token_priority": 9e-06},
            300000 * 9e-06 + 500 * 9e-06,
            id="request-tier-rate",
        ),
        pytest.param(
            {"input_cost_per_token_priority": 5e-06, "output_cost_per_token_priority": 1e-05},
            300000 * 5e-06 + 500 * 1e-05,
            id="request-tier-rate-equal-to-the-deployment-rate",
        ),
        pytest.param({}, 300000 * 7e-05 + 500 * 1.4e-04, id="no-request-prices"),
    ],
)
def test_a_request_tier_rate_outranks_the_tier_threshold_a_deployment_saved_in_another_currency(
    monkeypatch, requested_tier, in_model_info, currency, request_prices, billed
):
    rate, base_in, base_out, threshold_in, threshold_out = _PRIORITY_PRICES_ENTERED[currency]
    entered: Final = {
        "input_cost_per_token_priority": base_in,
        "output_cost_per_token_priority": base_out,
        "input_cost_per_token_above_272k_tokens_priority": threshold_in,
        "output_cost_per_token_above_272k_tokens_priority": threshold_out,
    }
    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog("priority"))
    router: Final = Router(
        model_list=[_priority_deployment("chat-deployment", entered, currency, rate, in_model_info)]
    )

    cost: Final = _routed_chat_bill(router, request_prices, prompt_tokens=300000, service_tier=requested_tier)

    assert cost == pytest.approx(billed)


def test_a_fallback_to_an_unmarked_deployment_carries_no_held_or_copied_prices_from_the_first_attempt(monkeypatch):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _service_tier_catalog("priority"))
    marked: Final = _chat_deployment({**_PRIORITY_BASE, **_OWN_272K_PRIORITY_THRESHOLD}, {})
    unmarked: Final = {
        "model_name": "held-chat",
        "litellm_params": {"model": "openai/held-chat", "api_key": "sk-test", "input_cost_per_token": 3e-06},
        "model_info": {"id": "unmarked-deployment"},
    }
    router: Final = Router(model_list=[marked, unmarked])
    request: Final = {"input_cost_per_token_priority": 9e-06, "output_cost_per_token_priority": 9e-06}

    after_fallback: Final = _routed_chat_bill(
        router,
        request,
        prompt_tokens=300000,
        service_tier="priority",
        deployment_ids=("chat-deployment", "unmarked-deployment"),
    )
    alone: Final = _routed_chat_bill(
        router, request, prompt_tokens=300000, service_tier="priority", deployment_ids=("unmarked-deployment",)
    )

    assert after_fallback == pytest.approx(alone)


def test_a_request_price_equal_to_one_in_another_buckets_model_info_still_overrides_the_held_prices(monkeypatch):
    monkeypatch.setitem(litellm.model_cost, "held-chat", _OFF_PEAK_CATALOG)
    router: Final = Router(model_list=[_chat_deployment(_DEPLOYMENT_TOKENS, {})])
    stale_bucket: Final = {"model_info": {"id": "chat-deployment", "input_cost_per_token": 9e-06}}

    cost: Final = _routed_chat_bill(router, {"input_cost_per_token": 9e-06, "litellm_metadata": stale_bucket})

    assert cost == pytest.approx(1000 * 9e-06 + 500 * 6e-06)


_DECISIONS_TOKEN_RATES_CATALOG: Final = {
    **_CATALOG_TOKENS,
    "input_cost_per_token_decisions": 5e-05,
    "output_cost_per_token_decisions": 1e-04,
}


@pytest.mark.parametrize("in_model_info", [False, True], ids=["litellm-params", "model-info"])
@pytest.mark.parametrize(
    ("deployment_prices", "request_prices", "billed"),
    [
        pytest.param(_DEPLOYMENT_TOKENS, _DEPLOYMENT_TOKENS, 0.006, id="request-tokens-equal-to-the-deployment-ones"),
        pytest.param(
            {"input_cost_per_token": 3e-06},
            {"output_cost_per_token": 2e-06},
            1000 * 3e-06 + 500 * 2e-06,
            id="request-output-equal-to-the-catalog-plain-rate",
        ),
        pytest.param({}, _CATALOG_TOKENS, 0.002, id="request-tokens-equal-to-the-catalog-plain-rates"),
        pytest.param({}, _REQUEST_TOKENS, 0.0135, id="request-tokens-over-the-catalog-decisions-rates"),
    ],
)
def test_a_routed_decisions_call_bills_its_request_token_rates_over_the_held_decisions_rates(
    monkeypatch, in_model_info, deployment_prices, request_prices, billed
):
    monkeypatch.setitem(
        litellm.model_cost,
        "parallel_ai/held-decider",
        {"litellm_provider": "parallel_ai", "mode": "decisions", **_DECISIONS_TOKEN_RATES_CATALOG},
    )
    deployment: Final = (
        _decider("eur-decider", {}, deployment_prices) if in_model_info else _decider("eur-decider", deployment_prices)
    )
    router: Final = Router(model_list=[deployment])

    assert _routed_decisions_cost(_shaped_deployments(router, "eur-decider"), request_prices) == pytest.approx(billed)
