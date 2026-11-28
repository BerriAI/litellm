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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final, Literal

import pytest
from _pytest.mark.structures import ParameterSet
from coverage_registry.schema import CostCheck, CostPricing, LlmCapability, LlmRoute
from e2e_config import unique_marker
from e2e_metadata import Capability, Domain, Mode, Provider, Route, Subject, meta, step
from lifecycle import ResourceManager
from llm_translation.cost_oracle import (
    BilledUsage,
    CostLines,
    MissingUsage,
    Normalized,
    Rates,
    chat_usage,
    price,
    same_cost,
)
from llm_translation.sdk_clients import SdkClients
from models import (
    CostMapEntry,
    KeyGenerateBody,
    LiteLLMParamsBody,
    ModelInfoBody,
    ModelNewBody,
    SpendLogRow,
    TeamNewBody,
    Usage,
)
from proxy_client import ProxyClient
from quota_management.spend_tracking.spend_e2e_client import SpendClient

Pricing = CostPricing
Check = CostCheck
Endpoint = Literal["chat_completions", "messages", "responses"]
Streaming = Literal["stream", "nonstream"]

CHECKS: Final[tuple[Check, ...]] = ("calculation", "attribution", "reconciliation")
PRICINGS: Final[tuple[Pricing, ...]] = ("default", "custom")

CUSTOM_INPUT_RATE: Final = 3.1e-05
CUSTOM_OUTPUT_RATE: Final = 7.3e-05
CUSTOM_CACHE_READ_RATE: Final = 1.1e-05
CUSTOM_CACHE_CREATION_RATE: Final = 4.3e-05
CUSTOM_REASONING_RATE: Final = 1.37e-04

ROLLUP_FLOOR: Final = 1 - 1e-6


@dataclass(frozen=True, slots=True, eq=False)
class Deployment:
    """One backend as an existing translation test registers it. `cost_map_key` is
    the cost-map entry litellm must price this backend under, so a regional or
    routed model id that resolves to another entry is billed at the wrong rate.
    `preconfigured_name` names a deployment the gateway config already serves, which
    the scenario calls as is instead of registering one."""

    route: LlmRoute
    provider: Provider
    backend: str
    cost_map_key: str
    custom_llm_provider: str
    litellm_params: LiteLLMParamsBody
    model_info: ModelInfoBody = field(default_factory=ModelInfoBody)
    preconfigured_name: str | None = None
    provider_live: bool = False


@dataclass(frozen=True, slots=True)
class Turn:
    """`request_id` is the id the proxy files this call's spend row under: the response
    body id on chat completions, Messages and Responses, the x-litellm-call-id on
    routes whose body carries no id (embeddings, native passthrough)."""

    request_id: str
    call_id: str
    usage: Normalized
    header_cost: float | None


@dataclass(frozen=True, slots=True)
class Rejected:
    """A call the provider refused with an error and no usage, so it bills nothing.
    The proxy files its failure row under the x-litellm-call-id."""

    call_id: str
    status_code: int

    @property
    def request_id(self) -> str:
        return self.call_id


Sent = Turn | Rejected


@dataclass(frozen=True, slots=True)
class Clients:
    """How a scenario reaches the proxy: the customer SDKs, or the shared transport
    for bodies the baseline test sends that way."""

    sdk: SdkClients
    proxy: ProxyClient


Driver = Callable[[Clients, str, str], tuple[Sent, ...]]


@dataclass(frozen=True, slots=True, eq=False)
class Scenario:
    """`sources` are the baseline translation tests whose request shape and model
    this scenario mirrors. `reasoning_split` says the surface reports a reasoning
    subcount for this backend, so custom pricing can give reasoning its own rate.
    `skip_reason` mirrors the skip mark of a baseline that is skipped, so the cost
    cell stays uncovered for the same reason. `call_id_in_metadata` holds for
    proxy-native LLM routes, whose spend rows persist
    the call id in `metadata.litellm_call_id` (legacy_spend_log_rows.py and
    rust_spend_log_rows.py both write it)."""

    endpoint: Endpoint
    deployment: Deployment
    capability: LlmCapability
    streaming: Streaming
    pricing: Pricing
    sources: tuple[str, ...]
    drive: Driver
    capabilities: tuple[Capability, ...] = ()
    variant: str = ""
    reasoning_split: bool = False
    call_id_in_metadata: bool = True
    skip_reason: str | None = None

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
        return Subject(
            domain=Domain.SPEND_BUDGETS,
            route=_ROUTES[self.endpoint],
            providers=(self.deployment.provider,),
            models=(self.deployment.backend,),
            capabilities=self.capabilities,
            mode=Mode.STREAM if self.streaming == "stream" else Mode.NONSTREAM,
        )


_ROUTES: Final[Mapping[Endpoint, Route]] = MappingProxyType(
    {
        "chat_completions": Route.CHAT_COMPLETIONS,
        "messages": Route.MESSAGES,
        "responses": Route.RESPONSES,
    }
)


@dataclass(frozen=True, slots=True)
class Attribution:
    key: str = field(repr=False)
    token: str
    team_id: str
    user_id: str
    model: str
    model_id: str | None


@dataclass(frozen=True, slots=True)
class Observation:
    scenario: Scenario
    attribution: Attribution
    rates: Rates
    started: datetime
    turns: tuple[Sent, ...]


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
            ),
        )
        for scenario in scenarios
    )


def scenario_of(request: pytest.FixtureRequest) -> Scenario:
    param: Final[object] = request.param  # pyright: ignore[reportAny]  # pytest declares FixtureRequest.param as Any
    assert isinstance(param, Scenario), f"observed is parametrized with Scenario values only, got {param!r}"
    return param


def custom_rates(*, reasoning_split: bool) -> Rates:
    return Rates(
        input=CUSTOM_INPUT_RATE,
        output=CUSTOM_OUTPUT_RATE,
        cache_read=CUSTOM_CACHE_READ_RATE,
        cache_creation=CUSTOM_CACHE_CREATION_RATE,
        reasoning=CUSTOM_REASONING_RATE if reasoning_split else CUSTOM_OUTPUT_RATE,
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
    )


def _declared_rates(proxy: ProxyClient, scenario: Scenario) -> Rates:
    match scenario.pricing:
        case "custom":
            return custom_rates(reasoning_split=scenario.reasoning_split)
        case "default":
            key: Final = scenario.deployment.cost_map_key
            entry: Final = proxy.model_cost_map().get(key)
            assert entry is not None, f"{scenario.id}: the proxy's cost map has no entry {key}"
            return cost_map_rates(entry, key)


def _priced_params(params: LiteLLMParamsBody, rates: Rates, pricing: Pricing) -> LiteLLMParamsBody:
    match pricing:
        case "default":
            return params
        case "custom":
            return params.model_copy(
                update={
                    "input_cost_per_token": rates.input,
                    "output_cost_per_token": rates.output,
                    "cache_read_input_token_cost": rates.cache_read,
                    "cache_creation_input_token_cost": rates.cache_creation,
                    "output_cost_per_reasoning_token": rates.reasoning,
                }
            )


def _serving_deployment(
    proxy: ProxyClient, resources: ResourceManager, scenario: Scenario, rates: Rates, marker: str
) -> tuple[str, str | None]:
    """The model name the scenario calls and the deployment id its rows must carry,
    None for a gateway-config deployment whose id the test does not own."""
    preconfigured: Final = scenario.deployment.preconfigured_name
    if preconfigured is not None:
        assert scenario.pricing == "default", f"{scenario.id}: a gateway-config deployment keeps its config pricing"
        return preconfigured, None
    model: Final = f"e2e-cost-{scenario.deployment.route}-{marker}"
    model_id: Final = proxy.register_model(
        ModelNewBody(
            model_name=model,
            litellm_params=_priced_params(scenario.deployment.litellm_params, rates, scenario.pricing),
            model_info=scenario.deployment.model_info,
        ),
        provider_live=scenario.deployment.provider_live,
    )
    resources.defer(lambda: proxy.delete_model(model_id))
    return model, model_id


@step("Add the scenario's deployment, a team, an internal user and a key for both, then send its requests")
def observe(clients: Clients, spend: SpendClient, resources: ResourceManager, scenario: Scenario) -> Observation:
    proxy: Final = clients.proxy
    started: Final = datetime.now(timezone.utc)
    marker: Final = unique_marker()
    rates: Final = _declared_rates(proxy, scenario)
    model, model_id = _serving_deployment(proxy, resources, scenario, rates, marker)
    team_id: Final = proxy.create_team(TeamNewBody(team_alias=f"e2e-cost-{marker}"))
    resources.defer(lambda: proxy.delete_team(team_id))
    user_id: Final = spend.create_user(
        email=f"e2e-cost-{marker}@example.com", role="internal_user", user_id=f"e2e-cost-{marker}"
    )
    resources.defer(lambda: spend.delete_user(user_id))
    record: Final = spend.generate_key_record(
        KeyGenerateBody(team_id=team_id, user_id=user_id, models=[model], key_alias=f"e2e-cost-{marker}")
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
        turns=scenario.drive(clients, record.key, model),
    )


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
    return chat_usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cached_tokens=cached if cached is not None else usage.cache_read_input_tokens,
        cache_creation_tokens=(
            usage.cache_creation_input_tokens if usage.cache_creation_input_tokens is not None else written
        ),
        reasoning_tokens=completion_details.reasoning_tokens if completion_details else None,
    )


def _settled(rows: list[SpendLogRow]) -> bool:
    return bool(rows) and all(row.spend is not None for row in rows)


@step("Wait for the spend log of every turn of the scenario in /spend/logs")
def turn_rows(proxy: ProxyClient, observation: Observation) -> tuple[tuple[SpendLogRow, ...], ...]:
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


def _assert_turn_billed(observation: Observation, index: int, turn: Turn, rows: tuple[SpendLogRow, ...]) -> None:
    label: Final = _label(observation, index)
    usage: Final = _billed(label, turn)
    expected: Final = price(usage, observation.rates)
    assert isinstance(expected, CostLines), f"{label}: usage {usage} cannot be priced: {expected}"
    assert usage.input_tokens > 0 and usage.output_tokens > 0, f"{label}: no billable usage in {usage}"
    row: Final = _only_row(label, turn, rows)
    assert same_cost(row.spend, expected.total), (
        f"{label}: spend row {row.spend} != independent price {expected.total} ({expected}) "
        f"of usage {usage} at {observation.rates}"
    )
    if observation.scenario.streaming == "nonstream":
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


def _identity(observation: Observation, row: SpendLogRow) -> Mapping[str, tuple[object, object]]:
    who: Final = observation.attribution
    deployment_id: Final = {} if who.model_id is None else {"model_id": (row.model_id, who.model_id)}
    return MappingProxyType(
        {
            **deployment_id,
            "api_key": (row.api_key, who.token),
            "team_id": (row.team_id, who.team_id),
            "user": (row.user, who.user_id),
            "model_group": (row.model_group, who.model),
        }
    )


def _assert_turn_attributed(observation: Observation, index: int, turn: Turn, rows: tuple[SpendLogRow, ...]) -> None:
    label: Final = _label(observation, index)
    usage: Final = _billed(label, turn)
    row: Final = _only_row(label, turn, rows)
    extra: Final = row.metadata.additional_usage_values if row.metadata else None
    stored_call_id: Final = row.metadata.litellm_call_id if row.metadata else None
    call_id: Final = (
        {"litellm_call_id": (stored_call_id, turn.call_id)} if observation.scenario.call_id_in_metadata else {}
    )
    expected: Final = {
        **_identity(observation, row),
        **call_id,
        "custom_llm_provider": (row.custom_llm_provider, observation.scenario.deployment.custom_llm_provider),
        "status": (row.status, "success"),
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
    wrong: Final = {name: pair for name, pair in expected.items() if pair[0] != pair[1]}
    assert not wrong, f"{label}: spend row fields as (stored, expected) that disagree: {wrong}"


def _assert_rejection_attributed(
    observation: Observation, index: int, rejected: Rejected, rows: tuple[SpendLogRow, ...]
) -> None:
    label: Final = _label(observation, index)
    row: Final = _only_row(label, rejected, rows)
    expected: Final = {**_identity(observation, row), "status": (row.status, "failure")}
    wrong: Final = {name: pair for name, pair in expected.items() if pair[0] != pair[1]}
    assert not wrong, f"{label}: failure row fields as (stored, expected) that disagree: {wrong}"


def assert_turns_attributed(
    proxy: ProxyClient, observation: Observation, rows: tuple[tuple[SpendLogRow, ...], ...]
) -> None:
    for index, (sent, found) in enumerate(zip(observation.turns, rows, strict=True)):
        match sent:
            case Turn():
                _assert_turn_attributed(observation, index, sent, found)
            case Rejected():
                _assert_rejection_attributed(observation, index, sent, found)
    expected: Final = frozenset(turn.request_id for turn in observation.turns)
    assert len(expected) == len(observation.turns), f"{observation.scenario.id}: two turns share a request id"
    on_key: Final = proxy.poll_logs_for_key(
        observation.attribution.key,
        min_rows=len(expected),
        predicate=lambda found: frozenset(row.request_id for row in found) >= expected,
    )
    stored: Final = sorted(row.request_id or "" for row in on_key)
    assert stored == sorted(expected), (
        f"{observation.scenario.id}: the key's spend rows {stored} are not exactly its turns {sorted(expected)}"
    )


def _rollups(spend: SpendClient, who: Attribution, total: float) -> Mapping[str, float]:
    """A positive total waits for each counter to reach it. A zero total has no
    threshold to wait on, so the caller has already waited for the usage export to
    count every request, and the counters are read as they stand."""
    if total == 0:
        return MappingProxyType(
            {
                "/key/info spend": spend.proxy.key_info(who.key).spend or 0.0,
                "/team/info spend": spend.team_spend(who.team_id),
                "/user/info spend": spend.user_spend(who.user_id),
            }
        )
    floor: Final = total * ROLLUP_FLOOR
    return MappingProxyType(
        {
            "/key/info spend": spend.poll_key_spend(who.key, minimum=floor),
            "/team/info spend": spend.poll_team_spend(who.team_id, minimum=floor),
            "/user/info spend": spend.poll_user_spend(who.user_id, minimum=floor),
        }
    )


def assert_rollups_reconcile(
    spend: SpendClient, observation: Observation, rows: tuple[tuple[SpendLogRow, ...], ...]
) -> None:
    """Every downstream surface against the sum of the scenario's own rows, not against
    the oracle, so a pricing failure in calculation cannot mask or fake this one."""
    scenario: Final = observation.scenario
    who: Final = observation.attribution
    billed: Final = tuple(
        _only_row(_label(observation, index), sent, found)
        for index, (sent, found) in enumerate(zip(observation.turns, rows, strict=True))
    )
    assert all(row.spend is not None for row in billed), f"{scenario.id}: a spend row carries no spend: {billed}"
    total: Final = math.fsum(row.spend or 0.0 for row in billed)
    export: Final = spend.poll_usage_export_row_for_key(
        who.token,
        start=observation.started - timedelta(days=1),
        end=datetime.now(timezone.utc) + timedelta(days=1),
        min_requests=len(billed),
    )
    assert export is not None, f"{scenario.id}: /user/daily/activity/aggregated never listed key {who.token}"
    assert export.metrics.api_requests == len(billed), (
        f"{scenario.id}: usage export counts {export.metrics.api_requests} requests for {len(billed)} turns"
    )
    observed: Final = {
        **_rollups(spend, who, total),
        "/user/daily/activity/aggregated spend": export.metrics.spend,
    }
    drifted: Final = {surface: value for surface, value in observed.items() if not same_cost(value, total)}
    assert not drifted, f"{scenario.id}: rollups that disagree with the rows' sum {total}: {drifted}"
