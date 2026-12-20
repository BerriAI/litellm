"""Live e2e: a deployment's custom per-token pricing is loaded, billed, and isolated.

Each test registers the deployment(s) it needs through /model/new (deleted on
teardown) instead of relying on a statically configured model, so the check is
self-contained and never inherits pricing another suite or a stale config left on
the shared proxy. Custom-priced deployments set input/output rates deliberately far
above the canonical price; the isolation sibling shares the same
gemini/gemini-3.8-flash backend but sets no override. Default prices are checked on
the basic chat translation tests' own calls. Behaviors checked:

- billing: the expected charge is computed here from the usage the caller got back
  and the configured rates, never by litellm's cost calculator. The logged input and
  output costs and the persisted spend must equal it, and the logged token counts
  must equal the returned usage (a base-rate bill lands ~100x lower than a custom
  one; a swapped input/output rate passes a total-only check but not this)
- reporting: /model/info surfaces the custom rates for the deployment
- isolation: the sibling keeps its own price; an override that leaks into the
  shared backend cost map (LIT-3897) misprices it, making the sibling's rate match
  the custom one and failing the isolation check
"""

from dataclasses import dataclass
from typing import Final

import pytest

from e2e_config import unique_marker
from e2e_metadata import Domain, Mode, Provider, Route, Subject, meta
from exact_billing import assert_billed, poll_billed_row
from proxy_client import ProxyClient
from lifecycle import ResourceManager
from models import LiteLLMParamsBody, ModelInfoEntry, Usage, uncached_token_charge
from sdk_clients import NO_PROXY_CACHE, SdkClients

pytestmark = pytest.mark.e2e

CUSTOM_INPUT_RATE: Final = 5e-05
CUSTOM_OUTPUT_RATE: Final = 1e-04


@dataclass(frozen=True, slots=True)
class _PricedRoute:
    provider: Provider
    params: LiteLLMParamsBody


GEMINI: Final = _PricedRoute(
    Provider.GEMINI,
    LiteLLMParamsBody(model="gemini/gemini-3.8-flash", api_key="os.environ/GEMINI_API_KEY"),
)
VERTEX: Final = _PricedRoute(
    Provider.VERTEX_AI,
    LiteLLMParamsBody(
        model="vertex_ai/gemini-3.8-flash", vertex_project="os.environ/VERTEXAI_PROJECT", vertex_location="global"
    ),
)
BEDROCK_CONVERSE: Final = _PricedRoute(
    Provider.BEDROCK,
    LiteLLMParamsBody(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        aws_access_key_id="os.environ/AWS_ACCESS_KEY_ID",
        aws_secret_access_key="os.environ/AWS_SECRET_ACCESS_KEY",
        aws_region_name="os.environ/AWS_REGION",
    ),
)
AZURE_OPENAI: Final = _PricedRoute(
    Provider.AZURE,
    LiteLLMParamsBody(
        model="azure/gpt-5.4-nano",
        api_base="os.environ/AZURE_API_BASE",
        api_key="os.environ/AZURE_API_KEY",
        api_version="v1",
    ),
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


def _provision(proxy: ProxyClient, resources: ResourceManager, prefix: str, params: LiteLLMParamsBody) -> str:
    """Register a fresh deployment (deleted on teardown) and return its model name.
    The marker keeps the name unique so concurrent runs on the shared proxy never
    collide."""
    model_name: Final = f"{prefix}-{unique_marker()}"
    model_id: Final = proxy.create_model(model_name, params)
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


def _uncached_call(sdk: SdkClients, key: str, model: str) -> tuple[str, Usage]:
    response: Final = sdk.openai(key).chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": f"reply with one word {unique_marker()}"}],
        max_tokens=16,
        extra_body=NO_PROXY_CACHE,
    )
    assert response.usage is not None, f"the response carried no usage to bill: {response}"
    return response.id, Usage.model_validate_json(response.usage.model_dump_json())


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
        assert_billed(poll_billed_row(proxy, scoped_key, response_id), usage, expected)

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
