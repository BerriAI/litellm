"""Live e2e: a deployment is billed exactly at its custom or default per-token price.

Each test registers the deployment(s) it needs through /model/new (deleted on
teardown) instead of relying on a statically configured model, so the check is
self-contained and never inherits pricing another suite or a stale config left on
the shared proxy. Custom-priced deployments set input/output rates deliberately far
above the canonical price. Default-priced ones set no override, so they bill at the
loaded cost map row, read from a billing replica's own catalog once every billing
replica reports the bundled map pinned by LITELLM_LOCAL_MODEL_COST_MAP=True. The
Azure default deployment names its row through model_info.base_model, the standard
Azure config, so its price never depends on the dated model name Azure answers with.
Behaviors checked:

- billing: the expected charge is computed here from the usage the caller got back
  and the selected rates, never by litellm's cost calculator. The logged input and
  output costs and the persisted spend must equal it, and the logged token counts
  must equal the returned usage (a base-rate bill lands ~100x lower than a custom
  one; a swapped input/output rate passes a total-only check but not this)
- reporting: /model/info surfaces the custom rates for the deployment
- isolation: the sibling keeps its own price; an override that leaks into the
  shared backend cost map (LIT-3897) misprices it, making the sibling's rate match
  the custom one and failing the isolation check
"""

import time
from dataclasses import dataclass
from math import isclose
from typing import Final

import pytest
from pydantic import BaseModel, RootModel

from e2e_config import unique_marker
from e2e_metadata import Domain, Mode, Provider, Route, Subject, meta
from proxy_client import ProxyClient
from e2e_http import Success
from lifecycle import ResourceManager
from models import (
    LiteLLMParamsBody,
    ModelInfoBody,
    ModelInfoEntry,
    ModelNewBody,
    SpendLogsParams,
    TokenCharge,
    Usage,
    default_token_charge,
    uncached_token_charge,
)
from sdk_clients import NO_PROXY_CACHE, SdkClients

pytestmark = pytest.mark.e2e

CUSTOM_INPUT_RATE: Final = 5e-05
CUSTOM_OUTPUT_RATE: Final = 1e-04


@dataclass(frozen=True, slots=True)
class _PricedRoute:
    provider: Provider
    params: LiteLLMParamsBody
    catalog_key: str
    default_base_model: str | None = None


GEMINI: Final = _PricedRoute(
    Provider.GEMINI,
    LiteLLMParamsBody(model="gemini/gemini-3.8-flash", api_key="os.environ/GEMINI_API_KEY"),
    "gemini/gemini-3.8-flash",
)
VERTEX: Final = _PricedRoute(
    Provider.VERTEX_AI,
    LiteLLMParamsBody(
        model="vertex_ai/gemini-3.8-flash", vertex_project="os.environ/VERTEXAI_PROJECT", vertex_location="global"
    ),
    "vertex_ai/gemini-3.8-flash",
)
BEDROCK_CONVERSE: Final = _PricedRoute(
    Provider.BEDROCK,
    LiteLLMParamsBody(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        aws_access_key_id="os.environ/AWS_ACCESS_KEY_ID",
        aws_secret_access_key="os.environ/AWS_SECRET_ACCESS_KEY",
        aws_region_name="os.environ/AWS_REGION",
    ),
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
)
AZURE_OPENAI: Final = _PricedRoute(
    Provider.AZURE,
    LiteLLMParamsBody(
        model="azure/gpt-5.4-nano",
        api_base="os.environ/AZURE_API_BASE",
        api_key="os.environ/AZURE_API_KEY",
        api_version="v1",
    ),
    "azure/gpt-5.4-nano",
    default_base_model="azure/gpt-5.4-nano",
)


def _routes(*routes: _PricedRoute) -> tuple[object, ...]:
    return tuple(
        pytest.param(
            route,
            id=route.provider.value,
            marks=meta(
                Subject(
                    domain=Domain.COST_MAP,
                    route=Route.SPEND_REPORTING,
                    providers=(route.provider,),
                    models=(route.params.model,),
                    mode=Mode.NONSTREAM,
                )
            ),
        )
        for route in routes
    )


class _CostBreakdown(BaseModel):
    input_cost: float | None = None
    output_cost: float | None = None
    service_tier: str | None = None
    vertex_location: str | None = None


class _RowMetadata(BaseModel):
    cost_breakdown: _CostBreakdown | None = None


class _SpendRow(BaseModel):
    request_id: str | None = None
    spend: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    metadata: _RowMetadata | None = None


class _SpendRows(RootModel[list[_SpendRow]]):
    pass


def _same_cost(actual: float | None, expected: float) -> bool:
    return actual is not None and isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-12)


def _provision(
    proxy: ProxyClient,
    resources: ResourceManager,
    prefix: str,
    params: LiteLLMParamsBody,
    base_model: str | None = None,
) -> str:
    """Register a fresh deployment (deleted on teardown) and return its model name.
    The marker keeps the name unique so concurrent runs on the shared proxy never
    collide."""
    model_name: Final = f"{prefix}-{unique_marker()}"
    model_id: Final = proxy.register_model(
        ModelNewBody(model_name=model_name, litellm_params=params, model_info=ModelInfoBody(base_model=base_model))
    )
    resources.defer(lambda: proxy.delete_model(model_id))
    return model_name


def _provision_custom_priced(proxy: ProxyClient, resources: ResourceManager, route: _PricedRoute = GEMINI) -> str:
    return _provision(
        proxy,
        resources,
        "custom-priced",
        route.params.model_copy(
            update={"input_cost_per_token": CUSTOM_INPUT_RATE, "output_cost_per_token": CUSTOM_OUTPUT_RATE}
        ),
    )


def _model_info_entry(entries: list[ModelInfoEntry], model_name: str) -> ModelInfoEntry:
    for entry in entries:
        if entry.model_name == model_name:
            return entry
    pytest.fail(f"{model_name} absent from /model/info; the override did not load")


def _poll_breakdown_row(proxy: ProxyClient, key: str, response_id: str) -> _SpendRow:
    """Poll /spend/logs until the call's row lands with a cost breakdown (rows
    flush ~60s behind the call via proxy_batch_write_at)."""
    deadline = time.monotonic() + proxy.poll_timeout
    while time.monotonic() < deadline:
        result = proxy.transport.get(
            "/spend/logs",
            headers=proxy.transport.master,
            params=SpendLogsParams(api_key=key),
            response_type=_SpendRows,
        )
        match result:
            case Success(data=data):
                rows = data.root
            case _:
                rows = []
        priced = [
            row
            for row in rows
            if row.metadata
            and row.metadata.cost_breakdown
            and row.metadata.cost_breakdown.input_cost is not None
        ]
        for row in priced:
            if row.request_id == response_id:
                return row
        time.sleep(proxy.poll_interval)
    pytest.fail("no spend row with a cost breakdown landed before the deadline")


def _uncached_call(sdk: SdkClients, key: str, model: str) -> tuple[str, Usage]:
    response: Final = sdk.openai(key).chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": f"reply with one word {unique_marker()}"}],
        max_tokens=16,
        extra_body=NO_PROXY_CACHE,
    )
    assert response.usage is not None, f"the response carried no usage to bill: {response}"
    return response.id, Usage.model_validate_json(response.usage.model_dump_json())


def _assert_billed(row: _SpendRow, usage: Usage, expected: TokenCharge) -> None:
    assert row.metadata and row.metadata.cost_breakdown  # guaranteed by the poll
    breakdown: Final = row.metadata.cost_breakdown
    assert (row.prompt_tokens, row.completion_tokens) == (usage.prompt_tokens, usage.completion_tokens), (
        f"logged tokens ({row.prompt_tokens}, {row.completion_tokens}) disagree with the returned usage {usage}"
    )
    assert _same_cost(breakdown.input_cost, expected.input_cost), (
        f"input_cost {breakdown.input_cost} != expected {expected.input_cost} for usage {usage}"
    )
    assert _same_cost(breakdown.output_cost, expected.output_cost), (
        f"output_cost {breakdown.output_cost} != expected {expected.output_cost} for usage {usage}"
    )
    assert _same_cost(row.spend, expected.total), (
        f"persisted spend {row.spend} != expected {expected.total} ({expected}) for usage {usage}"
    )


class TestCustomPricing:
    @pytest.mark.parametrize("route", _routes(GEMINI, VERTEX, BEDROCK_CONVERSE, AZURE_OPENAI))
    def test_custom_pricing_is_billed_at_configured_rate(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        scoped_key: str,
        sdk: SdkClients,
        route: _PricedRoute,
    ) -> None:
        model: Final = _provision_custom_priced(proxy, resources, route)
        response_id, usage = _uncached_call(sdk, scoped_key, model)
        expected: Final = uncached_token_charge(
            usage, input_rate=CUSTOM_INPUT_RATE, output_rate=CUSTOM_OUTPUT_RATE, reasoning_rate=CUSTOM_OUTPUT_RATE
        )
        _assert_billed(_poll_breakdown_row(proxy, scoped_key, response_id), usage, expected)

    @pytest.mark.parametrize("route", _routes(VERTEX, BEDROCK_CONVERSE, AZURE_OPENAI))
    def test_default_pricing_is_billed_at_loaded_cost_map_rate(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        scoped_key: str,
        sdk: SdkClients,
        route: _PricedRoute,
    ) -> None:
        rates: Final = proxy.pinned_cost_catalog().get(route.catalog_key)
        assert rates is not None, f"the loaded cost map has no {route.catalog_key} row"
        model: Final = _provision(proxy, resources, "default-priced", route.params, route.default_base_model)
        response_id, usage = _uncached_call(sdk, scoped_key, model)
        row: Final = _poll_breakdown_row(proxy, scoped_key, response_id)
        assert row.metadata and row.metadata.cost_breakdown  # guaranteed by the poll
        tier: Final = row.metadata.cost_breakdown.service_tier
        assert tier is None, f"the provider served the call on tier {tier!r}, so the standard rows do not apply"
        _assert_billed(row, usage, default_token_charge(usage, rates))

    @meta(
        Subject(
            domain=Domain.COST_MAP,
            route=Route.MODEL_MANAGEMENT,
        )
    )
    def test_model_info_reports_custom_pricing(
        self, proxy: ProxyClient, resources: ResourceManager
    ) -> None:
        model = _provision_custom_priced(proxy, resources)
        entry = _model_info_entry(proxy.model_info(), model)

        assert entry.litellm_params.input_cost_per_token == CUSTOM_INPUT_RATE, (
            f"/model/info litellm_params input rate "
            f"{entry.litellm_params.input_cost_per_token} != configured {CUSTOM_INPUT_RATE}"
        )
        assert entry.litellm_params.output_cost_per_token == CUSTOM_OUTPUT_RATE, (
            f"/model/info litellm_params output rate "
            f"{entry.litellm_params.output_cost_per_token} != configured {CUSTOM_OUTPUT_RATE}"
        )

    @meta(
        Subject(
            domain=Domain.COST_MAP,
            route=Route.MODEL_MANAGEMENT,
        )
    )
    def test_custom_pricing_is_isolated_from_sibling_deployment(
        self, proxy: ProxyClient, resources: ResourceManager
    ) -> None:
        # Register the override first so its rate is in the backend cost map before
        # the sibling resolves; a leak (LIT-3897) would then poison the sibling.
        custom = _provision_custom_priced(proxy, resources)
        sibling = _provision(proxy, resources, "base-flash", GEMINI.params)

        entries = {entry.model_name: entry for entry in proxy.model_info()}
        custom_entry = entries.get(custom)
        sibling_entry = entries.get(sibling)
        assert custom_entry is not None, f"{custom} absent from /model/info"
        assert sibling_entry is not None, f"{sibling} absent from /model/info"

        # The custom deployment overrides pricing; the sibling shares the same
        # gemini/gemini-3.8-flash backend but sets no override, so it must keep its
        # own price. Equal rates mean the override leaked into the shared cost map.
        assert (
            sibling_entry.model_info.input_cost_per_token
            != custom_entry.model_info.input_cost_per_token
        ), (
            f"{sibling} input rate {sibling_entry.model_info.input_cost_per_token} matches "
            f"{custom}'s override {custom_entry.model_info.input_cost_per_token}; "
            f"per-deployment custom pricing is not isolated"
        )
