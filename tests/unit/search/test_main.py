import datetime
import json
import secrets
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.cost.search.calculator import search_provider_cost_per_query
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.litellm_logging import Logging

EXA_SEARCH_URL: Final = "https://api.exa.ai/search"
TAVILY_SEARCH_URL: Final = "https://api.tavily.com/search"
LINKUP_SEARCH_URL: Final = "https://api.linkup.so/v1/search"
FIRECRAWL_SEARCH_URL: Final = "https://api.firecrawl.dev/v2/search"
PARALLEL_AI_SEARCH_URL: Final = "https://api.parallel.ai/v1/search"
EXA_REPORTED_COST: Final = 0.123456
EXA_REPLY_WITH_COST: Final = {
    "results": [{"title": "t", "url": "https://example.com"}],
    "costDollars": {"total": EXA_REPORTED_COST},
}
SEARCH_MODE_PRICES: Final = {
    "tavily/search": 0.002,
    "tavily/search-advanced": 0.007,
    "tavily/search-fast": 0.001,
    "linkup/search": 0.003,
    "linkup/search-deep": 0.011,
    "perplexity/search": 0.004,
    "perplexity/search-advanced": 0.009,
    "tavily/negotiated-search": 0.004,
}


@pytest.fixture
def _local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", GetModelCostMap.load_local_model_cost_map())


@pytest.fixture
def _search_mode_prices(_local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for model, price in SEARCH_MODE_PRICES.items():
        monkeypatch.setitem(
            litellm.model_cost,
            model,
            {"input_cost_per_query": price, "litellm_provider": model.split("/", 1)[0], "mode": "search"},
        )


def _proxy_style_logging_obj() -> Logging:
    """The proxy builds the logging object from the request body before the router adds the search tool's
    litellm_params, so the per-tool price only reaches cost tracking if the search call itself records it."""
    return Logging(
        model="exa-search",
        messages=[],
        stream=False,
        call_type="search",
        start_time=datetime.datetime.now(),
        litellm_call_id="search-tool-price",
        function_id="f",
    )


@pytest.mark.usefixtures("_local_model_cost_map")
def test_webiq_search_reports_the_catalog_query_cost(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://api.microsoft.ai/v3/search/web").respond(
        json={"webResults": [{"title": "A source", "url": "https://example.com", "content": "A passage"}]}
    )
    response: Final = litellm.search(query="litellm release notes", search_provider="webiq", api_key="test-webiq-key")

    assert response._hidden_params["response_cost"] > 0
    assert response._hidden_params["response_cost"] == pytest.approx(
        litellm.model_cost["webiq/search"]["input_cost_per_query"]
    )


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize("reported_cost", (None, EXA_REPORTED_COST))
def test_search_bills_search_tool_input_cost_per_query(
    respx_mock: respx.MockRouter, reported_cost: float | None
) -> None:
    respx_mock.post(EXA_SEARCH_URL).respond(
        json={"results": [], **({"costDollars": {"total": reported_cost}} if reported_cost is not None else {})}
    )
    map_price, _ = search_provider_cost_per_query(model="exa_ai/search", custom_llm_provider="exa_ai")
    configured_price: Final = 0.05
    assert map_price not in (0.0, configured_price)

    map_priced: Final = litellm.search(
        query="litellm release notes",
        search_provider="exa_ai",
        api_key="test-exa-key",
        litellm_logging_obj=_proxy_style_logging_obj(),
    )
    tool_priced: Final = litellm.search(
        query="litellm release notes",
        search_provider="exa_ai",
        api_key="test-exa-key",
        input_cost_per_query=configured_price,
        litellm_logging_obj=_proxy_style_logging_obj(),
    )

    assert map_priced._hidden_params["response_cost"] == pytest.approx(
        map_price if reported_cost is None else reported_cost
    )
    assert tool_priced._hidden_params["response_cost"] == pytest.approx(configured_price)
    assert respx_mock.calls.last.request.content.find(b"input_cost_per_query") == -1


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize("reported_cost", (None, EXA_REPORTED_COST))
def test_unpriced_fallback_search_tool_is_billed_at_its_own_price_not_the_failed_primarys(
    respx_mock: respx.MockRouter,
    reported_cost: float | None,
) -> None:
    respx_mock.post(EXA_SEARCH_URL).mock(
        side_effect=(
            httpx.Response(500, json={"error": "primary down"}),
            httpx.Response(
                200,
                json={
                    "results": [],
                    **({"costDollars": {"total": reported_cost}} if reported_cost is not None else {}),
                },
            ),
        )
    )
    map_price, _ = search_provider_cost_per_query(model="exa_ai/search", custom_llm_provider="exa_ai")
    primary_price: Final = 0.05
    assert map_price != primary_price
    shared_by_every_fallback_attempt: Final = _proxy_style_logging_obj()

    with pytest.raises(litellm.InternalServerError):
        litellm.search(
            query="litellm release notes",
            search_provider="exa_ai",
            api_key="test-exa-key",
            input_cost_per_query=primary_price,
            litellm_logging_obj=shared_by_every_fallback_attempt,
        )
    fallback: Final = litellm.search(
        query="litellm release notes",
        search_provider="exa_ai",
        api_key="test-exa-key",
        litellm_logging_obj=shared_by_every_fallback_attempt,
    )

    assert fallback._hidden_params["response_cost"] == pytest.approx(
        map_price if reported_cost is None else reported_cost
    )


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize("registered", (False, True))
@pytest.mark.parametrize("price_field", ("input_cost_per_query", "tiered_pricing"))
@pytest.mark.parametrize(
    "exa_reply", [EXA_REPLY_WITH_COST, {"results": []}], ids=["exa-reports-a-cost", "exa-reports-no-cost"]
)
def test_an_exa_price_someone_set_overrides_the_cost_exa_reports_and_litellms_tiers(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    registered: bool,
    price_field: str,
    exa_reply: Mapping[str, object],
) -> None:
    respx_mock.post(EXA_SEARCH_URL).respond(json=exa_reply)
    tier_price, _ = search_provider_cost_per_query(
        model="exa_ai/search", custom_llm_provider="exa_ai", optional_params={"max_results": 25}
    )
    set_price: Final = 0.003
    assert set_price not in (tier_price, EXA_REPORTED_COST)
    price: Final = (
        set_price
        if price_field == "input_cost_per_query"
        else [{"input_cost_per_query": set_price, "max_results_range": [0, 100]}]
    )
    if registered:
        litellm.register_model(
            {"exa_ai/search": {price_field: price, "litellm_provider": "exa_ai", "mode": "search"}},
            persist_across_reloads=False,
        )
    else:
        monkeypatch.setitem(
            litellm.model_cost, "exa_ai/search", {**litellm.model_cost["exa_ai/search"], price_field: price}
        )

    response: Final = litellm.search(
        query="litellm release notes", search_provider="exa_ai", api_key="test-exa-key", max_results=25
    )

    assert response.hidden_params["response_cost"] == pytest.approx(set_price)


@pytest.mark.usefixtures("_local_model_cost_map")
def test_registering_litellms_own_exa_tiers_still_overrides_the_cost_exa_reports(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(EXA_SEARCH_URL).respond(json=EXA_REPLY_WITH_COST)
    tier_price: Final = litellm.model_cost["exa_ai/search"]["tiered_pricing"][0]["input_cost_per_query"]
    assert tier_price != EXA_REPORTED_COST
    litellm.register_model(
        {
            "exa_ai/search": {
                "tiered_pricing": litellm.model_cost["exa_ai/search"]["tiered_pricing"],
                "litellm_provider": "exa_ai",
                "mode": "search",
            }
        }
    )

    response: Final = litellm.search(
        query="litellm release notes", search_provider="exa_ai", api_key="test-exa-key", max_results=25
    )

    assert response.hidden_params["response_cost"] == pytest.approx(tier_price)


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize(("search_type", "expected_cost"), [("lite", 0.002), ("auto", EXA_REPORTED_COST)])
def test_a_price_set_for_one_exa_search_type_applies_only_to_that_type(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, search_type: str, expected_cost: float
) -> None:
    respx_mock.post(EXA_SEARCH_URL).respond(json=EXA_REPLY_WITH_COST)
    monkeypatch.setitem(
        litellm.model_cost,
        "exa_ai/search-lite",
        {"input_cost_per_query": 0.002, "litellm_provider": "exa_ai", "mode": "search"},
    )

    response: Final = litellm.search(
        query="litellm release notes", search_provider="exa_ai", api_key="test-exa-key", type=search_type
    )

    assert json.loads(respx_mock.calls.last.request.content)["type"] == search_type
    assert response.hidden_params["response_cost"] == pytest.approx(expected_cost)


@pytest.mark.usefixtures("_local_model_cost_map")
def test_a_flat_price_registered_on_a_tiered_search_entry_beats_its_tiers() -> None:
    tier_price, _ = search_provider_cost_per_query(
        model="firecrawl/search", custom_llm_provider="firecrawl", optional_params={"max_results": 15}
    )
    registered_price: Final = 0.002
    assert tier_price != registered_price
    litellm.register_model(
        {
            "firecrawl/search": {
                "input_cost_per_query": registered_price,
                "litellm_provider": "firecrawl",
                "mode": "search",
            }
        },
        persist_across_reloads=False,
    )

    assert search_provider_cost_per_query(
        model="firecrawl/search", custom_llm_provider="firecrawl", optional_params={"max_results": 15}
    ) == pytest.approx((registered_price, 0.0))


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize("mode", ("auto", "deep"))
def test_the_cost_exa_reports_is_billed_when_the_cost_map_has_no_exa_entry(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    respx_mock.post(EXA_SEARCH_URL).respond(json=EXA_REPLY_WITH_COST)
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {key: value for key, value in litellm.model_cost.items() if not key.startswith("exa_ai/")},
    )

    response: Final = litellm.search(
        query="litellm release notes", search_provider="exa_ai", api_key="test-exa-key", type=mode
    )

    assert response.hidden_params["response_cost"] == pytest.approx(EXA_REPORTED_COST)


@pytest.mark.usefixtures("_search_mode_prices")
@pytest.mark.parametrize(
    ("provider", "optional_params", "expected"),
    [
        ("tavily", {"search_depth": "advanced"}, 0.007),
        ("tavily", {"search_depth": "fast"}, 0.001),
        ("tavily", {"search_depth": "basic"}, 0.002),
        ("tavily", {"search_depth": "ultra-fast"}, 0.002),
        ("tavily", {}, 0.002),
        ("tavily", None, 0.002),
        ("tavily", {"search_depth": ["advanced"]}, 0.002),
        ("tavily", {"depth": "advanced"}, 0.002),
        ("linkup", {"depth": "deep"}, 0.011),
        ("linkup", {"depth": "standard"}, 0.003),
        ("linkup", {}, 0.003),
        ("linkup", {"search_depth": "deep"}, 0.003),
        ("perplexity", {"search_depth": "advanced", "depth": "advanced"}, 0.004),
    ],
    ids=[
        "tavily-advanced",
        "tavily-fast",
        "tavily-basic-has-no-entry",
        "tavily-mode-without-entry",
        "tavily-no-mode",
        "tavily-no-params",
        "tavily-non-string-mode",
        "tavily-ignores-linkup-param",
        "linkup-deep",
        "linkup-standard-has-no-entry",
        "linkup-no-mode",
        "linkup-ignores-tavily-param",
        "provider-without-mode-param-keeps-base-entry",
    ],
)
def test_search_cost_is_the_price_entry_of_the_requested_mode(
    provider: str, optional_params: Mapping[str, object] | None, expected: float
) -> None:
    cost: Final = search_provider_cost_per_query(
        model=f"{provider}/search", custom_llm_provider=provider, optional_params=optional_params
    )
    assert cost == pytest.approx((expected, 0.0))


@pytest.mark.usefixtures("_search_mode_prices")
@pytest.mark.parametrize(
    ("requested_depth", "reported_parameters", "priced_model"),
    (
        (None, {"search_depth": "advanced"}, "tavily/search-advanced"),
        (None, {"search_depth": "basic"}, "tavily/search"),
        (None, None, "tavily/search"),
        (None, {"search_depth": ["advanced"]}, "tavily/search"),
        ("basic", {"search_depth": "advanced"}, "tavily/search"),
    ),
)
def test_tavily_search_bills_the_depth_selected_upstream_when_not_explicit(
    respx_mock: respx.MockRouter,
    requested_depth: str | None,
    reported_parameters: Mapping[str, str | list[str]] | None,
    priced_model: str,
) -> None:
    route: Final = respx_mock.post(TAVILY_SEARCH_URL).respond(
        json={"results": [], "auto_parameters": reported_parameters},
    )
    depth: Final = {} if requested_depth is None else {"search_depth": requested_depth}

    response: Final = litellm.search(
        query="Compare battery storage technologies",
        search_provider="tavily",
        api_key="test-tavily-key",
        auto_parameters=True,
        **depth,
    )

    assert len(route.calls) == 1
    assert json.loads(route.calls.last.request.content) == {
        "query": "Compare battery storage technologies",
        "auto_parameters": True,
        **depth,
    }
    assert response.hidden_params["response_cost"] == pytest.approx(SEARCH_MODE_PRICES[priced_model])


@pytest.mark.usefixtures("_search_mode_prices")
def test_tavily_search_keeps_the_fixed_tool_price_when_depth_is_selected_upstream(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(TAVILY_SEARCH_URL).respond(json={"results": [], "auto_parameters": {"search_depth": "advanced"}})
    configured_price: Final = 0.03

    response: Final = litellm.search(
        query="Compare battery storage technologies",
        search_provider="tavily",
        api_key="test-tavily-key",
        auto_parameters=True,
        input_cost_per_query=configured_price,
    )

    assert response.hidden_params["response_cost"] == pytest.approx(configured_price)


@pytest.mark.usefixtures("_search_mode_prices")
def test_a_registered_search_model_keeps_its_own_price_for_an_advanced_search() -> None:
    cost: Final = search_provider_cost_per_query(
        model="tavily/negotiated-search", custom_llm_provider="tavily", optional_params={"search_depth": "advanced"}
    )
    assert cost == pytest.approx((0.004, 0.0))


@pytest.fixture
def _loaded_catalog_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {key: dict(entry) for key, entry in GetModelCostMap.loaded_model_cost_map().items()},
    )


MODE_CASES: Final = (
    pytest.param("tavily", "tavily/search", {"search_depth": "advanced"}, id="tavily"),
    pytest.param("tavily", "tavily/tavily/search", {"search_depth": "advanced"}, id="tavily-sdk-spelling"),
    pytest.param("linkup", "linkup/search", {"depth": "deep"}, id="linkup"),
    pytest.param("seltz", "seltz/search", {"tier": "base"}, id="seltz"),
)


def _register(monkeypatch: pytest.MonkeyPatch, entry: str, price: float) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        entry,
        {"input_cost_per_query": price, "litellm_provider": entry.split("/", 1)[0], "mode": "search"},
    )


def _mode_entry(provider: str, optional_params: Mapping[str, object]) -> str:
    return f"{provider}/search-{next(iter(optional_params.values()))}"


@pytest.mark.usefixtures("_loaded_catalog_prices")
@pytest.mark.parametrize(("provider", "model", "optional_params"), MODE_CASES)
def test_the_catalog_mode_price_applies_when_nothing_is_registered_at_runtime(
    provider: str, model: str, optional_params: Mapping[str, object]
) -> None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    mode_price: Final = catalog[_mode_entry(provider, optional_params)]["input_cost_per_query"]
    assert mode_price != catalog[f"{provider}/search"]["input_cost_per_query"]
    cost: Final = search_provider_cost_per_query(
        model=model, custom_llm_provider=provider, optional_params=optional_params
    )
    assert cost == pytest.approx((mode_price, 0.0))


@pytest.mark.usefixtures("_loaded_catalog_prices")
@pytest.mark.parametrize(
    ("provider", "optional_params"),
    [
        ("tavily", {"search_depth": "ultra-fast"}),
        ("tavily", {"search_depth": 7}),
        ("tavily", {"search_depth": ["advanced"]}),
        ("linkup", {"depth": "standard"}),
        ("linkup", {"depth": "DEEP"}),
    ],
    ids=["tavily-ultra-fast", "tavily-int", "tavily-list", "linkup-standard", "linkup-uppercase"],
)
def test_a_mode_without_its_own_catalog_entry_gets_the_catalog_base_price(
    provider: str, optional_params: Mapping[str, object]
) -> None:
    cost: Final = search_provider_cost_per_query(
        model=f"{provider}/search", custom_llm_provider=provider, optional_params=optional_params
    )
    base_price: Final = GetModelCostMap.loaded_model_cost_map()[f"{provider}/search"]["input_cost_per_query"]
    assert cost == pytest.approx((base_price, 0.0))


@pytest.mark.usefixtures("_loaded_catalog_prices")
@pytest.mark.parametrize(("provider", "model", "optional_params"), MODE_CASES)
def test_a_runtime_price_on_the_generic_entry_keeps_applying_to_a_mode_without_a_runtime_price(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str, optional_params: Mapping[str, object]
) -> None:
    _register(monkeypatch, f"{provider}/search", 0.004)
    cost: Final = search_provider_cost_per_query(
        model=model, custom_llm_provider=provider, optional_params=optional_params
    )
    assert cost == pytest.approx((0.004, 0.0))


@pytest.mark.usefixtures("_loaded_catalog_prices")
@pytest.mark.parametrize(("provider", "model", "optional_params"), MODE_CASES)
def test_a_runtime_price_on_the_mode_entry_wins_over_a_runtime_price_on_the_generic_entry(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str, optional_params: Mapping[str, object]
) -> None:
    _register(monkeypatch, f"{provider}/search", 0.004)
    _register(monkeypatch, _mode_entry(provider, optional_params), 0.011)
    cost: Final = search_provider_cost_per_query(
        model=model, custom_llm_provider=provider, optional_params=optional_params
    )
    assert cost == pytest.approx((0.011, 0.0))


@pytest.mark.usefixtures("_loaded_catalog_prices")
@pytest.mark.parametrize("tier", ["base", "BASE", " Base "])
def test_seltz_tier_spelling_uses_the_base_catalog_price(tier: str) -> None:
    cost: Final = search_provider_cost_per_query(
        model="seltz/search", custom_llm_provider="seltz", optional_params={"tier": tier}
    )
    base_price: Final = GetModelCostMap.loaded_model_cost_map()["seltz/search-base"]["input_cost_per_query"]
    assert cost == pytest.approx((base_price, 0.0))


@pytest.mark.usefixtures("_loaded_catalog_prices")
@pytest.mark.parametrize(
    ("optional_params", "entry"),
    [
        (None, "seltz/search"),
        ({}, "seltz/search"),
        ({"tier": "pro"}, "seltz/search-pro"),
        ({"tier": "turbo"}, "seltz/search"),
    ],
)
def test_seltz_omitted_or_unknown_tier_keeps_the_default_catalog_price(
    optional_params: Mapping[str, object] | None, entry: str
) -> None:
    cost: Final = search_provider_cost_per_query(
        model="seltz/search", custom_llm_provider="seltz", optional_params=optional_params
    )
    price: Final = GetModelCostMap.loaded_model_cost_map()[entry]["input_cost_per_query"]
    assert cost == pytest.approx((price, 0.0))


def test_seltz_catalog_records_the_published_tier_prices() -> None:
    catalog: Final = GetModelCostMap.load_local_model_cost_map()
    # https://docs.seltz.ai/pricing read 2026-11-19. Pro is $5 per 1,000 searches and the default tier.
    # Base is $3 per 1,000 searches.
    assert catalog["seltz/search"]["input_cost_per_query"] == pytest.approx(0.005)
    assert catalog["seltz/search-pro"]["input_cost_per_query"] == pytest.approx(0.005)
    assert catalog["seltz/search-base"]["input_cost_per_query"] == pytest.approx(0.003)
    assert catalog["seltz/search"]["litellm_provider"] == "seltz"
    assert catalog["seltz/search"]["source"] == "https://docs.seltz.ai/pricing"


@pytest.mark.usefixtures("_local_model_cost_map")
def test_sync_seltz_base_search_reports_the_base_price_and_sends_the_tier_as_written(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://api.seltz.ai/v1/search").respond(json={"documents": []})
    response: Final = litellm.search(
        query="litellm release notes", search_provider="seltz", api_key="test-seltz-key", tier=" Base "
    )
    assert json.loads(respx_mock.calls.last.request.content)["tier"] == " Base "
    assert response.hidden_params["response_cost"] == pytest.approx(
        litellm.model_cost["seltz/search-base"]["input_cost_per_query"]
    )


@pytest.mark.usefixtures("_search_mode_prices")
def test_sync_tavily_advanced_search_reports_the_advanced_price(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(TAVILY_SEARCH_URL).respond(json={"results": [{"title": "t", "url": "https://example.com"}]})
    response: Final = litellm.search(
        query="litellm release notes", search_provider="tavily", api_key="test-tavily-key", search_depth="advanced"
    )
    assert json.loads(respx_mock.calls.last.request.content)["search_depth"] == "advanced"
    assert response.hidden_params["response_cost"] == pytest.approx(0.007)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_search_mode_prices")
async def test_async_linkup_deep_search_reports_the_deep_price(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(LINKUP_SEARCH_URL).respond(
        json={"results": [{"type": "text", "name": "t", "url": "https://example.com", "content": "c"}]}
    )
    response: Final = await litellm.asearch(
        query="litellm release notes", search_provider="linkup", api_key="test-linkup-key", depth="deep"
    )
    assert json.loads(respx_mock.calls.last.request.content)["depth"] == "deep"
    assert response.hidden_params["response_cost"] == pytest.approx(0.011)


def test_search_tool_name_is_not_sent_to_a_provider_api(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(TAVILY_SEARCH_URL).respond(json={"results": []})

    litellm.search(query="q", search_provider="tavily", api_key="test-tavily-key", search_tool_name="web-search")

    assert "search_tool_name" not in json.loads(route.calls.last.request.content)


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize(
    "params", ({"type": "deep"}, {}, {"type": None}), ids=("explicit-mode", "default-mode", "null-mode")
)
def test_exa_pricing_apis_keep_the_requested_mode(respx_mock: respx.MockRouter, params: Mapping[str, object]) -> None:
    respx_mock.post(EXA_SEARCH_URL).respond(json=EXA_REPLY_WITH_COST)
    mode: Final = params.get("type") or "auto"
    price: Final = 0.321
    litellm.register_model(
        {f"exa_ai/search-{mode}": {"input_cost_per_query": price, "litellm_provider": "exa_ai", "mode": "search"}},
        persist_across_reloads=False,
    )
    response: Final = litellm.search(query="mode", search_provider="exa_ai", api_key="test-key", **params)

    assert response.hidden_params["response_cost"] == pytest.approx(price)
    assert sum(
        litellm.cost_per_token(
            model="exa_ai/search", custom_llm_provider="exa_ai", call_type="search", response=response
        )
    ) == pytest.approx(price)
    assert litellm.completion_cost(
        completion_response=response, model="exa_ai/search", custom_llm_provider="exa_ai", call_type="search"
    ) == pytest.approx(price)


@pytest.mark.usefixtures("_local_model_cost_map")
def test_exa_native_result_count_bills_the_same_operator_tier(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(EXA_SEARCH_URL).respond(json=EXA_REPLY_WITH_COST)
    price: Final = 0.456
    litellm.register_model(
        {
            "exa_ai/search": {
                "tiered_pricing": [
                    {"input_cost_per_query": 0.123, "max_results_range": [0, 10]},
                    {"input_cost_per_query": price, "max_results_range": [11, 100]},
                ]
            }
        },
        persist_across_reloads=False,
    )
    for params in ({"max_results": 50}, {"numResults": 50}, {"max_results": None, "numResults": 50}):
        response: Final = litellm.search(query="count", search_provider="exa_ai", api_key="test-key", **params)
        assert json.loads(route.calls.last.request.content)["numResults"] == 50
        assert response.hidden_params["response_cost"] == pytest.approx(price)


@pytest.mark.usefixtures("_local_model_cost_map")
def test_an_exa_flat_price_registered_with_its_own_surcharges_bills_them_too() -> None:
    litellm.register_model(
        {
            "exa_ai/search": {
                "input_cost_per_query": 0.006,
                "cost_per_additional_result": 0.002,
                "output_cost_per_billable_unit": 0.003,
            }
        },
        persist_across_reloads=False,
    )

    assert search_provider_cost_per_query(
        "exa_ai/search",
        "exa_ai",
        optional_params={"max_results": 25, "contents": {"summary": True}},
        search_response={"results": [{}] * 12, "provider_metadata": {"costDollars": {"total": 1}}},
    ) == pytest.approx((0.006 + 2 * 0.002 + 12 * 0.003, 0.0))


@pytest.mark.usefixtures("_local_model_cost_map")
def test_a_flat_exa_mode_price_ignores_surcharges_registered_on_the_generic_entry() -> None:
    litellm.register_model(
        {
            "exa_ai/search": {"cost_per_additional_result": 0.002, "output_cost_per_billable_unit": 0.003},
            "exa_ai/search-deep": {"input_cost_per_query": 0.02},
        },
        persist_across_reloads=False,
    )

    assert search_provider_cost_per_query(
        "exa_ai/search",
        "exa_ai",
        optional_params={"type": "deep", "max_results": 25, "contents": {"summary": True}},
        search_response={"results": [{}] * 12, "provider_metadata": {"costDollars": {"total": 1}}},
    ) == pytest.approx((0.02, 0.0))


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize("flat_first", [True, False])
def test_latest_exa_price_survives_a_metadata_registration(flat_first: bool) -> None:
    flat: Final = {"input_cost_per_query": litellm.model_cost["exa_ai/search"]["input_cost_per_query"]}
    tiers: Final = {"tiered_pricing": [{"input_cost_per_query": 0.456, "max_results_range": [0, 100]}]}
    for price in (flat, tiers) if flat_first else (tiers, flat):
        litellm.register_model({"exa_ai/search": price}, persist_across_reloads=False)
    litellm.register_model({"exa_ai/search": {"metadata": {"notes": "operator note"}}}, persist_across_reloads=False)
    assert search_provider_cost_per_query(
        "exa_ai/search",
        "exa_ai",
        optional_params={"max_results": 50},
        search_response={"provider_metadata": {"costDollars": {"total": 1}}},
    ) == (0.456 if flat_first else flat["input_cost_per_query"], 0.0)


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize(
    ("mode", "price_row", "summaries"),
    [
        ("auto", "exa_ai/search", 12),
        ("fast", "exa_ai/search", 12),
        ("instant", "exa_ai/search-instant", 12),
        ("lite", "exa_ai/search-lite", 0),
        ("deep-lite", "exa_ai/search-deep-lite", 12),
        ("deep", "exa_ai/search-deep", 12),
        ("deep-reasoning", "exa_ai/search-deep-reasoning", 12),
    ],
)
def test_missing_receipt_prices_one_joined_query_with_extra_results_and_summaries(
    mode: str, price_row: str, summaries: int
) -> None:
    base: Final = litellm.model_cost[price_row]["input_cost_per_query"]
    params: Final = {"type": mode, "max_results": 12, "numResults": 50, "contents": {"summary": {}}}
    # https://exa.ai/docs/admin/pricing (2026-12-11): $0.001 per extra result and per summarized page.
    assert search_provider_cost_per_query(
        "exa_ai/search", "exa_ai", number_of_queries=3, optional_params=params
    ) == pytest.approx((base + (2 + summaries) * 0.001, 0))


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize("generic_has_flat_price", [False, True])
def test_catalog_missing_an_exa_mode_uses_the_shipped_mode_estimate(
    monkeypatch: pytest.MonkeyPatch,
    generic_has_flat_price: bool,
) -> None:
    mode_price: Final = litellm.model_cost["exa_ai/search-deep"]["input_cost_per_query"]
    generic: Final = litellm.model_cost["exa_ai/search"]
    monkeypatch.delitem(litellm.model_cost, "exa_ai/search-deep")
    if not generic_has_flat_price:
        monkeypatch.setitem(
            litellm.model_cost, "exa_ai/search", {k: v for k, v in generic.items() if k != "input_cost_per_query"}
        )
    assert search_provider_cost_per_query("exa_ai/search", "exa_ai", optional_params={"type": "deep"}) == (
        mode_price,
        0.0,
    )


@pytest.mark.usefixtures("_local_model_cost_map")
def test_exa_estimate_uses_the_catalog_surcharges_for_deep_search(monkeypatch: pytest.MonkeyPatch) -> None:
    generic: Final = litellm.model_cost["exa_ai/search"]
    monkeypatch.setitem(
        litellm.model_cost,
        "exa_ai/search",
        {**generic, "cost_per_additional_result": 0.002, "output_cost_per_billable_unit": 0.003},
    )
    base: Final = litellm.model_cost["exa_ai/search-deep"]["input_cost_per_query"]
    assert search_provider_cost_per_query(
        "exa_ai/search", "exa_ai", optional_params={"type": "deep", "max_results": 12, "contents": {"summary": {}}}
    ) == pytest.approx((base + 2 * 0.002 + 12 * 0.003, 0))


class _PreCallRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.optional_params: list[object] = []  # mutable-ok: test recorder of hook calls
        self.request_bodies: list[object] = []  # mutable-ok: test recorder of hook calls

    def log_pre_api_call(self, model, messages, kwargs) -> None:
        self.optional_params.append(kwargs.get("optional_params"))
        self.request_bodies.append(kwargs.get("additional_args", {}).get("complete_input_dict"))


def test_a_search_tools_aws_keys_sign_the_request_but_never_reach_logging_callbacks(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway: Final = "https://web.gateway.bedrock-agentcore.us-west-2.amazonaws.com/mcp"
    access_key_id: Final = "-".join(("access", secrets.token_hex(8)))
    secret_access_key: Final = "-".join(("secret", secrets.token_hex(16)))
    gateway_keys: Final = ["-".join(("gateway", secrets.token_hex(12)))]
    route: Final = respx_mock.post(gateway).respond(
        json={"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "[]"}]}}
    )
    recorder: Final = _PreCallRecorder()
    monkeypatch.delenv("AGENTCORE_GATEWAY_TOKEN", raising=False)
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    litellm.search(
        query="litellm budgets",
        search_provider="agentcore",
        api_base=gateway,
        aws_region_name="us-west-2",
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        api_keys=gateway_keys,
        max_tokens_per_page=256,
    )

    assert f"Credential={access_key_id}/" in route.calls.last.request.headers["authorization"]
    logged: Final = json.dumps(recorder.optional_params, default=str)
    assert (logged.count("us-west-2"), recorder.optional_params[0]["max_tokens_per_page"]) == (1, 256)
    assert [secret for secret in (access_key_id, secret_access_key, *gateway_keys) if secret in logged] == []


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_a_secret_in_nested_provider_params_reaches_the_provider_but_never_logging_callbacks(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    secret: Final = "-".join(("Bearer", secrets.token_hex(16)))
    route: Final = respx_mock.post(FIRECRAWL_SEARCH_URL).respond(json={"success": True, "data": {"web": []}})
    recorder: Final = _PreCallRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request: Final = {
        "query": "litellm budgets",
        "search_provider": "firecrawl",
        "api_key": "test-key",
        "scrapeOptions": {"formats": ["markdown"], "headers": {"Authorization": secret}},
    }

    if use_async:
        await litellm.asearch(**request)
    else:
        litellm.search(**request)

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["scrapeOptions"] == request["scrapeOptions"]
    logged: Final = json.dumps([recorder.optional_params, recorder.request_bodies], default=str)
    assert (secret in logged, logged.count("markdown")) == (False, 2)


@pytest.mark.parametrize(
    ("search_provider", "url", "reply", "accepted", "drop_params", "unknown_param_sent"),
    [
        ("firecrawl", FIRECRAWL_SEARCH_URL, {"data": {"web": []}}, {"includeDomains": ["litellm.ai"]}, True, False),
        ("parallel_ai", PARALLEL_AI_SEARCH_URL, {"results": []}, {"include_image_url": True}, True, False),
        ("firecrawl", FIRECRAWL_SEARCH_URL, {"data": {"web": []}}, {"includeDomains": ["litellm.ai"]}, False, True),
        ("tavily", TAVILY_SEARCH_URL, {"results": []}, {"include_domains": ["litellm.ai"]}, True, True),
    ],
    ids=["firecrawl-drops", "parallel-drops", "firecrawl-without-drop-params", "tavily-takes-any-param"],
)
def test_drop_params_drops_only_params_a_strict_provider_refuses_and_is_never_sent(
    respx_mock: respx.MockRouter,
    search_provider: str,
    url: str,
    reply: dict[str, object],
    accepted: dict[str, object],
    drop_params: bool,
    unknown_param_sent: bool,
) -> None:
    route: Final = respx_mock.post(url).respond(json=reply)
    drop: Final = {"drop_params": True} if drop_params else {}

    litellm.search(
        query="litellm budgets",
        search_provider=search_provider,
        api_key="test-key",
        not_a_provider_param="x",
        **accepted,
        **drop,
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert ({key: sent.get(key) for key in accepted}, "not_a_provider_param" in sent, "drop_params" in sent) == (
        accepted,
        unknown_param_sent,
        False,
    )
