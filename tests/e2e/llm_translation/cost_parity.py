"""Shared harness for the cost parity suites (test_cost_parity_*_e2e.py).

A scenario mirrors one existing translation test's request shape and model, runs on
its own deployment, team, internal user and key, and is judged by three separate
checks that each read the proxy on their own:

- calculation: each turn's spend row and cost header equal the cost_oracle price of
  the usage the caller was shown, at the cost-map rates of the scenario's declared
  cost-map key (default pricing) or at the rates the test configured (custom pricing)
- attribution: exactly one spend row per turn, found by the response id and matched
  on the x-litellm-call-id, joined to the scenario's key, team, user, model alias and
  deployment, carrying the turn's token counts, and no other row on the key
- reconciliation: /key/info, /team/info, /user/info and the usage export row of
  /user/daily/activity/aggregated all equal the sum of the scenario's spend rows

The `observed` fixture each suite defines is module scoped and parametrized
indirectly, so the three checks of one scenario share one execution, pytest tears a
scenario down before the next one starts, and `--dist loadfile` keeps the file on
one worker. A scenario whose traffic fails errors all three of its checks.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal

import pytest
from _pytest.mark.structures import ParameterSet
from coverage_registry.schema import CostCheck, CostPricing, LlmCapability, LlmRoute
from e2e_config import unique_marker
from e2e_http import unwrap
from e2e_metadata import Capability, Domain, Mode, Provider, Route, Subject, meta, step
from lifecycle import ResourceManager
from llm_translation.cost_oracle import (
    BilledUsage,
    CostLines,
    MissingUsage,
    Normalized,
    Rates,
    UnitUsage,
    chat_usage,
    price,
    price_units,
    same_cost,
)
from llm_translation.sdk_clients import SdkClients
from models import (
    CostMapEntry,
    KeyGenerateBody,
    KeyGenerateResponse,
    LiteLLMParamsBody,
    ModelInfoBody,
    ModelNewBody,
    SpendLogRow,
    SpendLogsParams,
    TeamNewBody,
    Usage,
)
from proxy_client import Converged, ProxyClient, await_converged
from quota_management.spend_tracking.spend_e2e_client import DailyActivityKeyBreakdown, SpendClient

Pricing = CostPricing
Check = CostCheck
Endpoint = Literal[
    "chat_completions",
    "messages",
    "responses",
    "embeddings",
    "bedrock_native",
    "google_native",
    "rerank",
    "images_generations",
    "ocr",
    "realtime",
    "audio_transcriptions",
]
Streaming = Literal["stream", "nonstream"]

CHECKS: Final[tuple[Check, ...]] = ("calculation", "attribution", "reconciliation")
PRICINGS: Final[tuple[Pricing, ...]] = ("default", "custom")

CUSTOM_INPUT_RATE: Final = 3.1e-05
CUSTOM_OUTPUT_RATE: Final = 7.3e-05
CUSTOM_CACHE_READ_RATE: Final = 1.1e-05
CUSTOM_CACHE_CREATION_RATE: Final = 4.3e-05
CUSTOM_UNIT_RATE: Final = 0.37
CUSTOM_GROUNDING_RATE: Final = 0.041

ROLLUP_FLOOR: Final = 1 - 1e-6


UnitRateField = Literal["input_cost_per_query", "output_cost_per_image", "ocr_cost_per_page", "input_cost_per_second"]


@dataclass(frozen=True, slots=True)
class UnitRate:
    """USD per billed unit, for a deployment priced per search, image or page."""

    field: UnitRateField
    rate: float


DeclaredRates = Rates | UnitRate


@dataclass(frozen=True, slots=True, eq=False)
class Deployment:
    """One backend as an existing translation test registers it. `cost_map_key` is
    the cost-map entry litellm must price this backend under, so a regional or
    routed model id that resolves to another entry is billed at the wrong rate.
    `preconfigured_name` names a deployment the gateway config already serves, which
    the scenario calls as is instead of registering one. `unit_rate_field` names the
    cost-map and litellm_params field of a deployment billed per unit, not per token.
    `grounding` names the grounding tool whose per-request fee the calls incur, priced
    from the cost entry of the model the call is billed as
    (tool_call_cost_tracking.StandardBuiltInToolCostTracking._resolve_model_info): the
    backend's cost map entry by default, the deployment's own entry with custom pricing,
    which the custom variant gives its own grounding rate and the backend's billing unit.
    `runtime_params` builds the litellm_params at registration time, for a baseline
    that starts a provider edge in front of the backend (its shutdown deferred to the
    scenario's resources) or registers credentials read in the test process.
    `code_interpreter_fee_key` names the cost-map entry whose code_interpreter_cost_per_session
    prices each container session the backend opens, in both variants, the entry
    tool_call_cost_tracking.get_cost_for_code_interpreter reads."""

    route: LlmRoute
    provider: Provider
    backend: str
    cost_map_key: str
    custom_llm_provider: str
    litellm_params: LiteLLMParamsBody
    model_info: ModelInfoBody = field(default_factory=ModelInfoBody)
    preconfigured_name: str | None = None
    provider_live: bool = False
    unit_rate_field: UnitRateField | None = None
    grounding: Literal["search", "maps"] | None = None
    runtime_params: Callable[[ResourceManager], LiteLLMParamsBody] | None = None
    code_interpreter_fee_key: str | None = None


@dataclass(frozen=True, slots=True)
class Turn:
    """`request_id` is the id the client looks the turn's spend row up by: the response
    body id on chat completions and Messages, the x-litellm-call-id on Responses and on
    routes whose body carries no id (embeddings, native passthrough), which /spend/logs
    resolves through the row's call id when the row is filed under another id.
    `audit_call_ids` are the call ids of follow-up calls on the turn's resource
    (retrieve, delete) that bill nothing but may each log a row of their own.
    `leg` is the scenario deployment that served the turn: 0 the scenario's own,
    n its n-th entry in `Scenario.legs`. `trace` is a sanitized, numeric account of the
    usage the turn was priced from that only the calculation failure message prints."""

    request_id: str
    call_id: str
    usage: Normalized
    header_cost: float | None
    audit_call_ids: tuple[str, ...] = ()
    leg: int = 0
    trace: str = ""


@dataclass(frozen=True, slots=True)
class Rejected:
    """A call the provider refused with an error and no usage, so it bills nothing.
    The proxy files its failure row under the x-litellm-call-id."""

    call_id: str
    status_code: int

    @property
    def request_id(self) -> str:
        return self.call_id


@dataclass(frozen=True, slots=True)
class Interrupted:
    """A stream the upstream cut after it had delivered content. The proxy files a
    failure row under the call id and bills the usage it recovers from the chunks it
    already relayed (streaming_handler._record_partial_usage_for_failure, which
    prefers the usage the chunks report over a local count), so `usage` is the usage
    the delivered events reported. That is the proxy's partial accounting, which
    says nothing about what the provider invoices for the cut call. `trace` is a
    sanitized account of the delivered events (their order and usage counts) that only
    the partial checks' failure messages print."""

    call_id: str
    usage: Normalized
    trace: str = ""

    @property
    def request_id(self) -> str:
        return self.call_id


Sent = Turn | Rejected | Interrupted


@dataclass(frozen=True, slots=True)
class Clients:
    """How a scenario reaches the proxy: the customer SDKs, or the shared transport
    for bodies the baseline test sends that way."""

    sdk: SdkClients
    proxy: ProxyClient
    leg_models: tuple[str, ...] = ()


Driver = Callable[[Clients, str, str], tuple[Sent, ...]]


@dataclass(frozen=True, slots=True, eq=False)
class Scenario:
    """`sources` are the baseline translation tests whose request shape and model
    this scenario mirrors. `skip_reason` mirrors the skip mark of a baseline that is
    skipped, so the cost cell stays uncovered for the same reason. `cost_header` is
    False on routes that send no x-litellm-response-cost (native passthrough).
    `model_group_in_row` is False on provider passthrough routes, whose logging
    handlers forward without a router model group. `subject_route` overrides the
    endpoint's route in the test metadata (a passthrough path on a native endpoint).
    `key_allows_every_model` gives the key no model allow-list, for baselines whose
    request names a model other than the registered deployment. `row_deployment` is
    "none" where no deployment is routed (an unknown model, a generateContent
    passthrough, whose handlers only resolve a deployment for batches), so the row
    must carry no model_id; "registered" expects the scenario's deployment id.
    `session_row` marks a realtime websocket session: the proxy generates its call id
    server side and logs one row per session (RealtimeStreaming.log_messages), so the
    session's single turn is found as the only row on the scenario's fresh key.
    `call_id_in_metadata` holds for proxy-native LLM routes, whose spend rows persist
    the call id in `metadata.litellm_call_id` (legacy_spend_log_rows.py and
    rust_spend_log_rows.py both write it). `legs` are further deployments the scenario
    registers, before its own and at the same pricing variant, for turns another route
    serves or as a decoy a baseline registers first; the driver reaches them through
    `Clients.leg_models` and each turn names its leg; `legs_on_key` is False where the
    baseline's key allows only the scenario's own model. `edge_host`
    carries the baseline's provider_edge_host opt-in. `service_account_key` calls with
    a team service-account key, which belongs to the team and no user, so its rows
    and rollups name no user. `calculation_deferred_reason` skips the calculation check
    alone, with that reason, for a confirmed product gap the user deferred; its full
    price assertions stay as they are, and attribution and reconciliation still run.
    `calculation_blocked_reason` skips the calculation check alone where the usage it
    would price is not observable, naming the missing observable; attribution, without
    token counts it cannot know, and reconciliation still run."""

    endpoint: Endpoint
    deployment: Deployment
    capability: LlmCapability
    streaming: Streaming
    pricing: Pricing
    sources: tuple[str, ...]
    drive: Driver
    capabilities: tuple[Capability, ...] = ()
    variant: str = ""
    call_id_in_metadata: bool = True
    skip_reason: str | None = None
    cost_header: bool = True
    model_group_in_row: bool = True
    subject_route: Route | None = None
    key_allows_every_model: bool = False
    row_deployment: Literal["registered", "none"] = "registered"
    session_row: bool = False
    subject_mode: Mode | None = None
    legs: tuple[Deployment, ...] = ()
    edge_host: bool = False
    service_account_key: bool = False
    legs_on_key: bool = True
    calculation_deferred_reason: str | None = None
    calculation_blocked_reason: str | None = None

    @property
    def id(self) -> str:
        suffix: Final = f"-{self.variant}" if self.variant else ""
        return f"{self.deployment.route}-{self.capability}-{self.streaming}-{self.pricing}{suffix}"

    def cell_id(self, check: Check) -> str:
        suffix: Final = f"_{self.variant}" if self.variant else ""
        return (
            f"llm.{self.endpoint}.{self.deployment.route}.{self.capability}.{self.streaming}."
            f"{check}_{self.pricing}_rates{suffix}"
        )

    def subject(self) -> Subject:
        """Every deployment a turn reaches: the scenario's own and its legs, except legs
        kept off the key, which are decoys no turn reaches. Subject dedupes and sorts them."""
        exercised: Final = (self.deployment, *(self.legs if self.legs_on_key else ()))
        return Subject(
            domain=Domain.SPEND_BUDGETS,
            route=self.subject_route or _ROUTES[self.endpoint],
            providers=tuple(deployment.provider for deployment in exercised),
            models=tuple(deployment.backend for deployment in exercised),
            capabilities=self.capabilities,
            mode=self.subject_mode or (Mode.STREAM if self.streaming == "stream" else Mode.NONSTREAM),
        )


_ROUTES: Final[Mapping[Endpoint, Route]] = MappingProxyType(
    {
        "chat_completions": Route.CHAT_COMPLETIONS,
        "messages": Route.MESSAGES,
        "responses": Route.RESPONSES,
        "embeddings": Route.EMBEDDINGS,
        "bedrock_native": Route.PASSTHROUGH,
        "google_native": Route.GOOGLE_GENAI,
        "rerank": Route.RERANK,
        "images_generations": Route.IMAGES,
        "ocr": Route.OCR,
        "realtime": Route.REALTIME,
        "audio_transcriptions": Route.AUDIO,
    }
)


@dataclass(frozen=True, slots=True)
class Attribution:
    key: str = field(repr=False)
    token: str
    team_id: str
    user_id: str | None
    model: str
    model_id: str | None


@dataclass(frozen=True, slots=True)
class Leg:
    deployment: Deployment
    model: str
    model_id: str | None
    rates: DeclaredRates


@dataclass(frozen=True, slots=True)
class Observation:
    scenario: Scenario
    attribution: Attribution
    rates: DeclaredRates
    started: datetime
    turns: tuple[Sent, ...]
    legs: tuple[Leg, ...] = ()

    def leg(self, index: int) -> Leg:
        if index == 0:
            return Leg(
                deployment=self.scenario.deployment,
                model=self.attribution.model,
                model_id=self.attribution.model_id,
                rates=self.rates,
            )
        assert 0 < index <= len(self.legs), f"{self.scenario.id}: a turn names leg {index} of {len(self.legs)}"
        return self.legs[index - 1]


def scenario_params(scenarios: Sequence[Scenario], check: Check) -> tuple[ParameterSet, ...]:
    """Every scenario as a pytest param carrying the registry cell this check proves.
    All three checks take the same tuple in the same order, which is what lets pytest
    group their shared module-scoped execution."""
    return tuple(
        pytest.param(
            scenario,
            id=scenario.id,
            marks=(
                pytest.mark.covers(scenario.cell_id(check)),
                meta(scenario.subject()),
                *((pytest.mark.skip(reason=scenario.skip_reason),) if scenario.skip_reason else ()),
                *((pytest.mark.provider_edge_host,) if scenario.edge_host else ()),
                *(
                    (pytest.mark.skip(reason=scenario.calculation_deferred_reason),)
                    if check == "calculation" and scenario.calculation_deferred_reason
                    else ()
                ),
                *(
                    (pytest.mark.skip(reason=scenario.calculation_blocked_reason),)
                    if check == "calculation" and scenario.calculation_blocked_reason
                    else ()
                ),
            ),
        )
        for scenario in scenarios
    )


def scenario_of(request: pytest.FixtureRequest) -> Scenario:
    param: Final[object] = request.param  # pyright: ignore[reportAny]  # pytest declares FixtureRequest.param as Any
    assert isinstance(param, Scenario), f"observed is parametrized with Scenario values only, got {param!r}"
    return param


def custom_rates() -> Rates:
    """Flat per-token custom pricing has no reasoning rate of its own: litellm bills
    reasoning at the configured output rate (llm_cost_calc/utils.py _custom_pricing_rates),
    so the expected price does too."""
    return Rates(
        input=CUSTOM_INPUT_RATE,
        output=CUSTOM_OUTPUT_RATE,
        cache_read=CUSTOM_CACHE_READ_RATE,
        cache_creation=CUSTOM_CACHE_CREATION_RATE,
        reasoning=CUSTOM_OUTPUT_RATE,
    )


def cost_map_rates(entry: CostMapEntry, cost_map_key: str) -> Rates:
    assert entry.input_cost_per_token is not None and entry.output_cost_per_token is not None, (
        f"cost map entry {cost_map_key} declares no per-token input and output rates: {entry}"
    )
    return Rates(
        input=entry.input_cost_per_token,
        output=entry.output_cost_per_token,
        cache_read=entry.cache_read_input_token_cost,
        cache_creation=entry.cache_creation_input_token_cost,
        reasoning=entry.output_cost_per_reasoning_token,
        input_audio=entry.input_cost_per_audio_token,
        output_audio=entry.output_cost_per_audio_token,
        cache_read_audio=entry.cache_read_input_audio_token_cost,
    )


def _cost_map_unit_rate(entry: CostMapEntry, field: UnitRateField) -> float | None:
    match field:
        case "input_cost_per_query":
            return entry.input_cost_per_query
        case "output_cost_per_image":
            return entry.output_cost_per_image
        case "ocr_cost_per_page":
            return entry.ocr_cost_per_page
        case "input_cost_per_second":
            return entry.input_cost_per_second


def _grounding_rate(entry: CostMapEntry, kind: Literal["search", "maps"], key: str) -> float:
    rate: Final = (
        (entry.search_context_cost_per_query or {}).get("search_context_size_medium")
        if kind == "search"
        else entry.google_maps_grounding_cost_per_query
    )
    assert rate is not None, f"cost map entry {key} declares no {kind} grounding rate"
    return rate


def _with_grounding(rates: Rates, entry: CostMapEntry, kind: Literal["search", "maps"] | None, key: str) -> Rates:
    if kind is None:
        return rates
    return replace(
        rates,
        grounding_request=_grounding_rate(entry, kind, key),
        grounding_per_prompt=(entry.web_search_billing_unit or "per_prompt") == "per_prompt",
    )


def _declared_rates(proxy: ProxyClient, scenario: Scenario, deployment: Deployment) -> DeclaredRates:
    rates: Final = _token_or_unit_rates(proxy, scenario, deployment)
    fee_key: Final = deployment.code_interpreter_fee_key
    if fee_key is None or not isinstance(rates, Rates):
        return rates
    entry: Final = proxy.model_cost_map().get(fee_key)
    fee: Final = entry.code_interpreter_cost_per_session if entry else None
    assert fee is not None, f"{scenario.id}: cost map entry {fee_key} declares no code_interpreter_cost_per_session"
    return replace(rates, code_interpreter_session=fee)


def _with_custom_grounding(rates: Rates, entry: CostMapEntry, kind: Literal["search", "maps"] | None) -> Rates:
    """A custom-priced deployment's cost entry holds only what it declares
    (router_rust/surface/registry.deployment_model_cost_payload inherits no grounding
    field), and with no grounding rate litellm falls back to Google's list price per
    grounded prompt (llms/gemini/cost_calculator.py). The custom variant declares its
    own rate and the backend's billing unit, so its grounding bills at a rate it chose."""
    if kind is None:
        return rates
    return replace(
        rates,
        grounding_request=CUSTOM_GROUNDING_RATE,
        grounding_per_prompt=(entry.web_search_billing_unit or "per_prompt") == "per_prompt",
    )


def _token_or_unit_rates(proxy: ProxyClient, scenario: Scenario, deployment: Deployment) -> DeclaredRates:
    unit_field: Final = deployment.unit_rate_field
    grounding: Final = deployment.grounding
    if scenario.pricing == "custom" and grounding is None:
        return custom_rates() if unit_field is None else UnitRate(field=unit_field, rate=CUSTOM_UNIT_RATE)
    key: Final = deployment.cost_map_key
    entry: Final = proxy.model_cost_map().get(key)
    assert entry is not None, f"{scenario.id}: the proxy's cost map has no entry {key}"
    if scenario.pricing == "custom":
        return _with_custom_grounding(custom_rates(), entry, grounding)
    if unit_field is None:
        return _with_grounding(cost_map_rates(entry, key), entry, grounding, key)
    rate: Final = _cost_map_unit_rate(entry, unit_field)
    assert rate is not None, f"{scenario.id}: cost map entry {key} declares no {unit_field}"
    return UnitRate(field=unit_field, rate=rate)


def _priced_params(params: LiteLLMParamsBody, rates: DeclaredRates, pricing: Pricing) -> LiteLLMParamsBody:
    if pricing == "default":
        return params
    match rates:
        case UnitRate(field=field, rate=rate):
            return params.model_copy(update={field: rate})
        case Rates():
            return params.model_copy(
                update={
                    "input_cost_per_token": rates.input,
                    "output_cost_per_token": rates.output,
                    "cache_read_input_token_cost": rates.cache_read,
                    "cache_creation_input_token_cost": rates.cache_creation,
                }
            )


def _priced_grounding(
    params: LiteLLMParamsBody, info: ModelInfoBody, rates: DeclaredRates, kind: Literal["search", "maps"] | None
) -> tuple[LiteLLMParamsBody, ModelInfoBody]:
    if kind is None or not isinstance(rates, Rates) or rates.grounding_request is None:
        return params, info
    unit: Final = "per_prompt" if rates.grounding_per_prompt else "per_query"
    rate: Final = rates.grounding_request
    grounded: Final = (
        params.model_copy(update={"search_context_cost_per_query": {"search_context_size_medium": rate}})
        if kind == "search"
        else params.model_copy(update={"google_maps_grounding_cost_per_query": rate})
    )
    return grounded, info.model_copy(update={"web_search_billing_unit": unit})


def _serving_deployment(
    proxy: ProxyClient,
    resources: ResourceManager,
    scenario: Scenario,
    deployment: Deployment,
    rates: DeclaredRates,
    marker: str,
) -> tuple[str, str | None]:
    """The model name the scenario calls and the deployment id its rows must carry,
    None for a gateway-config deployment whose id the test does not own."""
    preconfigured: Final = deployment.preconfigured_name
    if preconfigured is not None:
        assert scenario.pricing == "default", f"{scenario.id}: a gateway-config deployment keeps its config pricing"
        return preconfigured, None
    model: Final = f"e2e-cost-{deployment.route}-{marker}"
    params: Final = (
        deployment.litellm_params if deployment.runtime_params is None else deployment.runtime_params(resources)
    )
    priced: Final = _priced_params(params, rates, scenario.pricing)
    registered, info = (
        _priced_grounding(priced, deployment.model_info, rates, deployment.grounding)
        if scenario.pricing == "custom"
        else (priced, deployment.model_info)
    )
    model_id: Final = proxy.register_model(
        ModelNewBody(model_name=model, litellm_params=registered, model_info=info),
        provider_live=deployment.provider_live,
    )
    resources.defer(lambda: proxy.delete_model(model_id))
    return model, model_id


@step("Add the scenario's deployment, a team, an internal user and a key for both, then send its requests")
def observe(clients: Clients, spend: SpendClient, resources: ResourceManager, scenario: Scenario) -> Observation:
    proxy: Final = clients.proxy
    started: Final = datetime.now(timezone.utc)
    marker: Final = unique_marker()
    legs: Final = tuple(_leg(proxy, resources, scenario, deployment, marker) for deployment in scenario.legs)
    rates: Final = _declared_rates(proxy, scenario, scenario.deployment)
    model, model_id = _serving_deployment(proxy, resources, scenario, scenario.deployment, rates, marker)
    team_id: Final = proxy.create_team(TeamNewBody(team_alias=f"e2e-cost-{marker}"))
    resources.defer(lambda: proxy.delete_team(team_id))
    user_id: Final = None if scenario.service_account_key else _scenario_user(spend, resources, marker)
    key_legs: Final = tuple(leg.model for leg in legs) if scenario.legs_on_key else ()
    record: Final = _scenario_key(
        spend,
        KeyGenerateBody(
            team_id=team_id,
            user_id=user_id,
            models=[] if scenario.key_allows_every_model else [model, *key_legs],
            key_alias=f"e2e-cost-{marker}",
        ),
        service_account=scenario.service_account_key,
    )
    resources.defer(lambda: proxy.delete_key(record.key))
    assert record.token, "/key/generate answered without the key's token hash"
    return Observation(
        scenario=scenario,
        attribution=Attribution(
            key=record.key, token=record.token, team_id=team_id, user_id=user_id, model=model, model_id=model_id
        ),
        rates=rates,
        started=started,
        turns=scenario.drive(replace(clients, leg_models=tuple(leg.model for leg in legs)), record.key, model),
        legs=legs,
    )


def _scenario_user(spend: SpendClient, resources: ResourceManager, marker: str) -> str:
    user_id: Final = spend.create_user(
        email=f"e2e-cost-{marker}@example.com", role="internal_user", user_id=f"e2e-cost-{marker}"
    )
    resources.defer(lambda: spend.delete_user(user_id))
    return user_id


def _scenario_key(spend: SpendClient, body: KeyGenerateBody, *, service_account: bool) -> KeyGenerateResponse:
    if not service_account:
        return spend.generate_key_record(body)
    return unwrap(
        spend.proxy.transport.post(
            "/key/service-account/generate",
            headers=spend.proxy.management_headers(),
            json=body,
            response_type=KeyGenerateResponse,
        )
    )


def _leg(
    proxy: ProxyClient, resources: ResourceManager, scenario: Scenario, deployment: Deployment, marker: str
) -> Leg:
    rates: Final = _declared_rates(proxy, scenario, deployment)
    model, model_id = _serving_deployment(proxy, resources, scenario, deployment, rates, f"{marker}-{unique_marker()}")
    return Leg(deployment=deployment, model=model, model_id=model_id, rates=rates)


CACHE_READ_ATTEMPTS: Final = 5


def cache_read_tokens(turn: Turn) -> int:
    return turn.usage.cache_read_tokens if isinstance(turn.usage, BilledUsage) else 0


def cache_write_tokens(turn: Turn) -> int:
    return turn.usage.cache_creation_tokens if isinstance(turn.usage, BilledUsage) else 0


def until_cache_read(send: Callable[[], Turn], attempts: int = CACHE_READ_ATTEMPTS) -> tuple[Turn, ...]:
    """Re-send the reading turn right away until the provider reports a cache read,
    at most `attempts` times, and fail the scenario if it never does. Every send is
    billed, so every send is a checked turn."""
    turn: Final = send()
    if cache_read_tokens(turn) > 0:
        return (turn,)
    assert attempts > 1, f"the provider reported no cache read on the last reading turn: {turn.usage}"
    return (turn, *until_cache_read(send, attempts - 1))


def chat_billed_usage(usage: Usage | None) -> Normalized:
    """Chat completions usage as litellm reports it: prompt tokens include the cache
    tokens, the cache read is `prompt_tokens_details.cached_tokens` (else the
    Anthropic-style top-level field), and completion tokens include reasoning."""
    if usage is None:
        return MissingUsage("usage")
    prompt_details: Final = usage.prompt_tokens_details
    completion_details: Final = usage.completion_tokens_details
    cached: Final = prompt_details.cached_tokens if prompt_details else None
    written: Final = prompt_details.cache_write_tokens if prompt_details else None
    grounded: Final = (
        (prompt_details.web_search_requests or 0) + (prompt_details.google_maps_grounding_requests or 0)
        if prompt_details
        else 0
    )
    return chat_usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cached_tokens=cached if cached is not None else usage.cache_read_input_tokens,
        cache_creation_tokens=(
            usage.cache_creation_input_tokens if usage.cache_creation_input_tokens is not None else written
        ),
        reasoning_tokens=completion_details.reasoning_tokens if completion_details else None,
        grounding_requests=grounded,
    )


def _settled(rows: list[SpendLogRow]) -> bool:
    return bool(rows) and all(row.spend is not None for row in rows)


@step("Wait for the spend log of every turn of the scenario in /spend/logs")
def turn_rows(proxy: ProxyClient, observation: Observation) -> tuple[tuple[SpendLogRow, ...], ...]:
    if observation.scenario.session_row:
        assert len(observation.turns) == 1, f"{observation.scenario.id}: a realtime session is one turn"
        return (tuple(proxy.poll_logs_for_key(observation.attribution.key, predicate=_settled)),)
    return tuple(
        tuple(proxy.poll_logs_for_request_id(turn.request_id, predicate=_settled)) for turn in observation.turns
    )


def _label(observation: Observation, index: int) -> str:
    return f"{observation.scenario.id} turn {index + 1}"


def _only_row(label: str, turn: Sent, rows: tuple[SpendLogRow, ...]) -> SpendLogRow:
    assert len(rows) == 1, f"{label}: expected exactly one spend row filed under {turn.request_id}, got {rows}"
    return rows[0]


def _billed(label: str, turn: Turn) -> BilledUsage:
    assert isinstance(turn.usage, BilledUsage), f"{label}: the caller's usage cannot be billed: {turn.usage}"
    return turn.usage


def _assert_units_billed(observation: Observation, index: int, turn: Turn, rows: tuple[SpendLogRow, ...]) -> None:
    label: Final = _label(observation, index)
    usage: Final = turn.usage
    rates: Final = observation.leg(turn.leg).rates
    assert isinstance(usage, UnitUsage) and isinstance(rates, UnitRate), f"{label}: {usage} against {rates}"
    assert usage.units > 0, f"{label}: the call reports no billed {usage.unit}"
    expected: Final = price_units(usage, rates.rate)
    assert isinstance(expected, float), f"{label}: {usage} cannot be priced: {expected}"
    row: Final = _only_row(label, turn, rows)
    assert same_cost(row.spend, expected), (
        f"{label}: spend row {row.spend} != {usage.units} {usage.unit}(s) x {rates.field} {rates.rate} = {expected}"
    )
    if observation.scenario.streaming == "nonstream" and observation.scenario.cost_header:
        assert same_cost(turn.header_cost, expected), (
            f"{label}: x-litellm-response-cost {turn.header_cost} != independent price {expected}"
        )


def _assert_turn_billed(observation: Observation, index: int, turn: Turn, rows: tuple[SpendLogRow, ...]) -> None:
    if isinstance(turn.usage, UnitUsage):
        _assert_units_billed(observation, index, turn, rows)
        return
    label: Final = _label(observation, index)
    usage: Final = _billed(label, turn)
    rates: Final = observation.leg(turn.leg).rates
    assert isinstance(rates, Rates), f"{label}: token usage {usage} against unit rates {rates}"
    expected: Final = price(usage, rates)
    assert isinstance(expected, CostLines), f"{label}: usage {usage} cannot be priced: {expected}"
    assert usage.input_tokens > 0, f"{label}: no billable input in {usage}"
    assert usage.output_tokens > 0 or observation.scenario.endpoint == "embeddings", f"{label}: no output in {usage}"
    row: Final = _only_row(label, turn, rows)
    assert same_cost(row.spend, expected.total), (
        f"{label}: spend row {row.spend} != independent price {expected.total} ({expected}) of usage {usage} at {rates}"
        + (f"; reported usage: {turn.trace}" if turn.trace else "")
    )
    if observation.scenario.streaming == "nonstream" and observation.scenario.cost_header:
        assert same_cost(turn.header_cost, expected.total), (
            f"{label}: x-litellm-response-cost {turn.header_cost} != independent price {expected.total}"
        )
    breakdown: Final = row.metadata.cost_breakdown if row.metadata else None
    components: Final = (
        ("cache_read_cost", expected.cache_read, breakdown.cache_read_cost if breakdown else None),
        ("cache_creation_cost", expected.cache_creation, breakdown.cache_creation_cost if breakdown else None),
    )
    wrong: Final = tuple(
        (name, stored, want) for name, want, stored in components if want and not same_cost(stored, want)
    )
    assert not wrong, f"{label}: cost breakdown components (name, stored, expected) that disagree: {wrong}"


def _assert_rejection_billed_nothing(
    observation: Observation, index: int, rejected: Rejected, rows: tuple[SpendLogRow, ...]
) -> None:
    label: Final = _label(observation, index)
    row: Final = _only_row(label, rejected, rows)
    assert row.spend == 0, (
        f"{label}: the provider refused the call ({rejected.status_code}) but its row bills {row.spend}"
    )


def assert_turns_billed_at_rates(observation: Observation, rows: tuple[tuple[SpendLogRow, ...], ...]) -> None:
    for index, (sent, found) in enumerate(zip(observation.turns, rows, strict=True)):
        match sent:
            case Turn():
                _assert_turn_billed(observation, index, sent, found)
            case Rejected():
                _assert_rejection_billed_nothing(observation, index, sent, found)
            case Interrupted():
                _assert_partial_billed(observation, index, sent, found)


def _assert_partial_billed(
    observation: Observation, index: int, cut: Interrupted, rows: tuple[SpendLogRow, ...]
) -> None:
    label: Final = _label(observation, index)
    usage: Final = cut.usage
    rates: Final = observation.rates
    assert isinstance(usage, BilledUsage), f"{label}: the delivered events report no billable usage: {usage}"
    assert isinstance(rates, Rates), f"{label}: token usage {usage} against unit rates {rates}"
    expected: Final = price(usage, rates)
    assert isinstance(expected, CostLines), f"{label}: usage {usage} cannot be priced: {expected}"
    row: Final = _only_row(label, cut, rows)
    assert same_cost(row.spend, expected.total), (
        f"{label}: the cut stream's failure row bills {row.spend}, not the partial usage it delivered, "
        f"{usage} at {rates} = {expected.total}; delivered events: {cut.trace}"
    )


def _deployment_expectation(
    observation: Observation, row: SpendLogRow, leg: Leg
) -> Mapping[str, tuple[object, object]]:
    """No deployment is routed: the row must name none. A registered deployment: the
    row must name it. A gateway-config deployment whose id the test does not own: unchecked."""
    if observation.scenario.row_deployment == "none":
        return MappingProxyType({"model_id": (row.model_id or None, None)})
    if leg.model_id is None:
        return MappingProxyType({})
    return MappingProxyType({"model_id": (row.model_id, leg.model_id)})


def _identity(observation: Observation, row: SpendLogRow, leg: Leg) -> Mapping[str, tuple[object, object]]:
    who: Final = observation.attribution
    deployment_id: Final = _deployment_expectation(observation, row, leg)
    model_group: Final[Mapping[str, tuple[object, object]]] = (
        {"model_group": (row.model_group, leg.model)} if observation.scenario.model_group_in_row else {}
    )
    return MappingProxyType(
        {
            **deployment_id,
            **model_group,
            "api_key": (row.api_key, who.token),
            "team_id": (row.team_id, who.team_id),
            "user": (row.user or None, who.user_id),
        }
    )


def _token_fields(row: SpendLogRow, usage: BilledUsage) -> Mapping[str, tuple[object, object]]:
    extra: Final = row.metadata.additional_usage_values if row.metadata else None
    return MappingProxyType(
        {
            "prompt_tokens": (row.prompt_tokens, usage.input_tokens),
            "completion_tokens": (row.completion_tokens, usage.output_tokens),
            "cache_read_input_tokens": (
                (extra.cache_read_input_tokens if extra else None) or 0,
                usage.cache_read_tokens,
            ),
            "cache_creation_input_tokens": (
                (extra.cache_creation_input_tokens if extra else None) or 0,
                usage.cache_creation_tokens,
            ),
        }
    )


def _assert_turn_attributed(observation: Observation, index: int, turn: Turn, rows: tuple[SpendLogRow, ...]) -> None:
    """A unit-billed turn has no token counts of its own, so its row is joined and
    attributed but not compared token by token."""
    label: Final = _label(observation, index)
    row: Final = _only_row(label, turn, rows)
    stored_call_id: Final = row.metadata.litellm_call_id if row.metadata else None
    call_id: Final[Mapping[str, tuple[object, object]]] = (
        {"litellm_call_id": (stored_call_id, turn.call_id)} if observation.scenario.call_id_in_metadata else {}
    )
    unpriceable: Final = observation.scenario.calculation_blocked_reason is not None and isinstance(
        turn.usage, MissingUsage
    )
    tokens: Final[Mapping[str, tuple[object, object]]] = (
        MappingProxyType({})
        if isinstance(turn.usage, UnitUsage) or unpriceable
        else _token_fields(row, _billed(label, turn))
    )
    leg: Final = observation.leg(turn.leg)
    expected: Final = {
        **_identity(observation, row, leg),
        **call_id,
        **tokens,
        "custom_llm_provider": (row.custom_llm_provider, leg.deployment.custom_llm_provider),
        "status": (row.status, "success"),
    }
    wrong: Final = {name: pair for name, pair in expected.items() if pair[0] != pair[1]}
    assert not wrong, f"{label}: spend row fields as (stored, expected) that disagree: {wrong}"


def _assert_rejection_attributed(
    observation: Observation, index: int, rejected: Rejected, rows: tuple[SpendLogRow, ...]
) -> None:
    label: Final = _label(observation, index)
    row: Final = _only_row(label, rejected, rows)
    expected: Final = {**_identity(observation, row, observation.leg(0)), "status": (row.status, "failure")}
    wrong: Final = {name: pair for name, pair in expected.items() if pair[0] != pair[1]}
    assert not wrong, f"{label}: failure row fields as (stored, expected) that disagree: {wrong}"


def _assert_partial_attributed(
    observation: Observation, index: int, cut: Interrupted, rows: tuple[SpendLogRow, ...]
) -> None:
    label: Final = _label(observation, index)
    row: Final = _only_row(label, cut, rows)
    usage: Final = cut.usage
    tokens: Final[Mapping[str, tuple[object, object]]] = (
        _token_fields(row, usage) if isinstance(usage, BilledUsage) else MappingProxyType({})
    )
    expected: Final = {
        **_identity(observation, row, observation.leg(0)),
        **tokens,
        "status": (row.status, "failure"),
    }
    wrong: Final = {name: pair for name, pair in expected.items() if pair[0] != pair[1]}
    assert not wrong, (
        f"{label}: cut stream's failure row fields as (stored, expected) that disagree: {wrong}; "
        f"delivered events: {cut.trace}"
    )


def assert_turns_attributed(
    proxy: ProxyClient, observation: Observation, rows: tuple[tuple[SpendLogRow, ...], ...]
) -> None:
    for index, (sent, found) in enumerate(zip(observation.turns, rows, strict=True)):
        match sent:
            case Turn():
                _assert_turn_attributed(observation, index, sent, found)
            case Rejected():
                _assert_rejection_attributed(observation, index, sent, found)
            case Interrupted():
                _assert_partial_attributed(observation, index, sent, found)
    expected: Final = _turn_request_ids(observation, rows)
    assert len(expected) == len(observation.turns), f"{observation.scenario.id}: two turns share a request id"
    own: Final = frozenset(_row_identity(row) for row in chain.from_iterable(rows))
    on_key: Final = proxy.poll_logs_for_key(
        observation.attribution.key,
        min_rows=len(expected),
        predicate=lambda found: frozenset(row.request_id for row in found) >= expected,
    )
    audits: Final = frozenset(chain.from_iterable(_audit_ids(sent) for sent in observation.turns))
    extra: Final = tuple(row for row in on_key if _row_identity(row) not in own)
    unexplained: Final = tuple(_row_identity(row) for row in extra if _audit_call(row, audits) is None)
    assert not unexplained, (
        f"{observation.scenario.id}: the key holds spend rows (request id, call id) {unexplained} that are neither "
        f"its turns {sorted(expected)} nor their follow-up calls {sorted(audits)}"
    )
    wrong: Final = tuple(
        (row.request_id, row.spend, row.team_id, row.user)
        for row in extra
        if (row.spend, row.team_id, row.user or None)
        != (0, observation.attribution.team_id, observation.attribution.user_id)
    )
    assert not wrong, f"{observation.scenario.id}: follow-up rows must bill 0 to the scenario's team and user: {wrong}"
    duplicated: Final = sorted(
        identity for identity in own if sum(_row_identity(row) == identity for row in on_key) != 1
    )
    assert not duplicated, f"{observation.scenario.id}: turns with other than one row on the key: {duplicated}"
    repeated_audits: Final = sorted(
        call_id for call_id in audits if sum(_audit_call(row, audits) == call_id for row in extra) > 1
    )
    assert not repeated_audits, f"{observation.scenario.id}: follow-up calls with more than one row: {repeated_audits}"


def _row_identity(row: SpendLogRow) -> tuple[str, str]:
    return (row.request_id or "", (row.metadata.litellm_call_id if row.metadata else None) or "")


def _audit_call(row: SpendLogRow, audits: frozenset[str]) -> str | None:
    """The follow-up call a row belongs to, by its request id or the call id it persists."""
    request_id, call_id = _row_identity(row)
    return request_id if request_id in audits else call_id if call_id in audits else None


def _turn_request_ids(observation: Observation, rows: tuple[tuple[SpendLogRow, ...], ...]) -> frozenset[str]:
    """The canonical request ids of the turns' own rows. A turn is looked up by the id
    the client holds, which /spend/logs also resolves through the row's call id, while
    the row may be filed under another id (a native passthrough row under the provider's
    response id), so the key's rows are matched against the rows the lookup resolved,
    each already held to exactly one row and, where the route persists it, its call id."""
    assert all(len(found) == 1 for found in rows), f"{observation.scenario.id}: a turn resolved other than one row"
    return frozenset(row.request_id or "" for row in chain.from_iterable(rows))


def _audit_ids(sent: Sent) -> tuple[str, ...]:
    match sent:
        case Turn():
            return sent.audit_call_ids
        case Rejected() | Interrupted():
            return ()


def _rollups(spend: SpendClient, who: Attribution, total: float) -> Mapping[str, float]:
    """A positive total waits for each counter to reach it. A zero total has no
    threshold to wait on, so the caller has already waited for the usage export to
    count every request, and the counters are read as they stand."""
    user_id: Final = who.user_id
    if total == 0:
        return MappingProxyType(
            {
                "/key/info spend": spend.proxy.key_info(who.key).spend or 0.0,
                "/team/info spend": spend.team_spend(who.team_id),
                **({} if user_id is None else {"/user/info spend": spend.user_spend(user_id)}),
            }
        )
    floor: Final = total * ROLLUP_FLOOR
    return MappingProxyType(
        {
            "/key/info spend": spend.poll_key_spend(who.key, minimum=floor),
            "/team/info spend": spend.poll_team_spend(who.team_id, minimum=floor),
            **({} if user_id is None else {"/user/info spend": spend.poll_user_spend(user_id, minimum=floor)}),
        }
    )


@dataclass(frozen=True, slots=True)
class _KeyLedger:
    rows: tuple[SpendLogRow, ...]
    export: DailyActivityKeyBreakdown | None


def _key_ledger(spend: SpendClient, observation: Observation) -> _KeyLedger:
    who: Final = observation.attribution
    return _KeyLedger(
        rows=tuple(spend.proxy.spend_logs(SpendLogsParams(api_key=who.key))),
        export=spend.usage_export_row_for_key(
            who.token,
            start=observation.started - timedelta(days=1),
            end=datetime.now(timezone.utc) + timedelta(days=1),
        ),
    )


def caller_issued(row: SpendLogRow) -> bool:
    """A row the usage export counts as a request: not an internal sub-call or settlement
    (metadata internal_call_origin) and not an earlier billed retry attempt, the two kinds
    db_spend_update_writer counts toward spend but not toward api_requests."""
    metadata: Final = row.metadata
    return metadata is None or (not metadata.internal_call_origin and metadata.billed_retry_attempt is not True)


def _export_counts_every_row(ledger: _KeyLedger, turn_ids: frozenset[str]) -> bool:
    return (
        ledger.export is not None
        and frozenset(row.request_id for row in ledger.rows) >= turn_ids
        and ledger.export.metrics.api_requests == sum(caller_issued(row) for row in ledger.rows)
    )


def assert_rollups_reconcile(
    spend: SpendClient, observation: Observation, rows: tuple[tuple[SpendLogRow, ...], ...]
) -> None:
    """Every downstream surface against the sum of the rows on the scenario's key, not
    against the oracle, so a pricing failure in calculation cannot mask or fake this one.
    The usage export counts one request per caller-issued spend row
    (db_spend_update_writer api_requests), so it must count the key's caller-issued rows,
    turns and zero-spend follow-ups alike, while every row's spend, internal ones
    included, counts toward the spend surfaces; both are read until they agree."""
    scenario: Final = observation.scenario
    billed: Final = tuple(
        _only_row(_label(observation, index), sent, found)
        for index, (sent, found) in enumerate(zip(observation.turns, rows, strict=True))
    )
    assert all(row.spend is not None for row in billed), f"{scenario.id}: a spend row carries no spend: {billed}"
    turn_ids: Final = _turn_request_ids(observation, rows)
    outcome: Final = await_converged(
        lambda: _key_ledger(spend, observation),
        converged=lambda ledger: _export_counts_every_row(ledger, turn_ids),
        timeout=spend.proxy.poll_timeout,
        interval=spend.proxy.poll_interval,
        now=time.monotonic,
        sleep=time.sleep,
    )
    ledger: Final = outcome.result if isinstance(outcome, Converged) else outcome.last_result
    assert ledger.export is not None, f"{scenario.id}: /user/daily/activity/aggregated never listed the scenario's key"
    assert isinstance(outcome, Converged), (
        f"{scenario.id}: usage export counts {ledger.export.metrics.api_requests} requests for the "
        f"{sum(caller_issued(row) for row in ledger.rows)} caller-issued of the {len(ledger.rows)} spend rows on the "
        f"key {sorted(row.request_id or '' for row in ledger.rows)}"
    )
    total: Final = math.fsum(row.spend or 0.0 for row in ledger.rows)
    observed: Final = {
        **_rollups(spend, observation.attribution, total),
        "/user/daily/activity/aggregated spend": ledger.export.metrics.spend,
    }
    drifted: Final = {surface: value for surface, value in observed.items() if not same_cost(value, total)}
    assert not drifted, f"{scenario.id}: rollups that disagree with the rows' sum {total}: {drifted}"
