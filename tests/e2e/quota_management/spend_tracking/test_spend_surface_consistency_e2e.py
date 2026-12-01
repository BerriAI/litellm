"""One priced request must land the same response_cost on every spend surface.

A customer reconciles the bill from whichever surface they look at: the spend
log row, the key's and the team's rolled-up spend on /key/info and /team/info,
the usage page's Export Usage Data CSV (the dashboard serializes the
/user/daily/activity/aggregated rows it already holds; there is no server-side
CSV endpoint), and the litellm_spend_metric counter Prometheus scrapes. Each is
written by a different writer (the spend log insert, the key and team rollups in
db_spend_update_writer, the daily spend tables, the Prometheus success callback),
so one of them can drift without the others noticing: the cause of the
key-versus-log mismatch in LIT-3620 and the export-versus-console mismatch in
LIT-5045. The deployment carries its own per-token rates, so the expected cost
is computed from the returned usage rather than read off any one surface, and
every surface is held to that number.

/metrics is per pod, so every replica the stack exports (PROXY_REPLICA_URLS) is
scraped directly and the samples merged; a stack that exports only its balancer
is scraped there until the pod that served the call answers. The request itself
is sent once.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby
from math import isclose
from types import MappingProxyType
from typing import Final

import pytest
from accounting_gateway import AccountingGateway, accounting_gateway
from accounting_ledger import (
    Account,
    Accounts,
    Charge,
    api_totals,
    await_api_totals,
    await_applied,
    delivery_problems,
    log_problems,
    read_ledger,
    totals_problems,
)
from e2e_config import provider_edge_base, unique_marker
from e2e_http import ProbeResult
from e2e_metadata import Domain, Mode, Provider, Subject, meta
from lifecycle import ResourceManager
from models import ChatBody, ChatMessage, KeyGenerateBody, LiteLLMParamsBody, ModelInfoBody, ModelNewBody, TeamNewBody
from prometheus_client.parser import text_string_to_metric_families
from proxy_client import Converged, ModelNotRegistered, ModelRegistered, await_converged
from spend_e2e_client import SpendClient, unwrap
from spend_reconciliation import INPUT_RATE, OUTPUT_RATE

pytestmark = pytest.mark.e2e

BACKEND: Final = "openai/gpt-5.6-luna"
SPEND_METRIC: Final = "litellm_spend_metric_total"
KEY_HASH_LABEL: Final = "hashed_api_key"
TEAM_LABEL: Final = "team"
GEMINI_BACKEND: Final = "gemini/gemini-3.8-flash"
VERTEX_BACKEND: Final = "vertex_ai/gemini-3.8-flash"
BEDROCK_BACKEND: Final = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
AZURE_BACKEND: Final = "azure/gpt-5.4-nano"

SeriesLabels = tuple[tuple[str, str], ...]


def _spend_series_for_key(scrapes: Mapping[str, ProbeResult], token: str) -> Mapping[SeriesLabels, float]:
    samples: Final = sorted(
        (tuple(sorted(sample.labels.items())), sample.value)
        for scrape in scrapes.values()
        if scrape.status_code == 200
        for family in text_string_to_metric_families(scrape.body)
        for sample in family.samples
        if sample.name == SPEND_METRIC and sample.labels.get(KEY_HASH_LABEL) == token
    )
    return MappingProxyType(
        {labels: sum(value for _, value in group) for labels, group in groupby(samples, key=lambda sample: sample[0])}
    )


def _poll_spend_series_for_key(client: SpendClient, token: str) -> Mapping[SeriesLabels, float]:
    outcome: Final = await_converged(
        client.scrape_metrics,
        converged=lambda scrapes: bool(_spend_series_for_key(scrapes, token)),
        timeout=client.proxy.poll_timeout,
        interval=client.proxy.poll_interval,
        now=time.monotonic,
        sleep=time.sleep,
    )
    scrapes: Final = outcome.result if isinstance(outcome, Converged) else outcome.last_result
    assert _spend_series_for_key(scrapes, token), (
        f"{SPEND_METRIC} never exposed a series for {KEY_HASH_LABEL}={token} on any replica; "
        f"last scrape status per replica: {({replica: scrape.status_code for replica, scrape in scrapes.items()})}"
    )
    return _spend_series_for_key(scrapes, token)


def _same_spend(actual: float | None, expected: float) -> bool:
    return actual is not None and isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)


class TestSpendSurfaceConsistency:
    @pytest.mark.replayable
    @pytest.mark.covers("quota_management.spend_tracking.surface_consistency.matches_every_surface")
    @meta(
        Subject(
            domain=Domain.SPEND_BUDGETS,
            providers=(Provider.OPENAI,),
            models=(BACKEND,),
            mode=Mode.NONSTREAM,
        )
    )
    def test_one_request_lands_the_same_spend_on_every_surface(
        self, client: SpendClient, resources: ResourceManager
    ) -> None:
        started: Final = datetime.now(timezone.utc)
        marker: Final = unique_marker()
        base: Final = provider_edge_base("openai")
        model: Final = f"e2e-spend-surfaces-{marker}"
        model_id: Final = client.proxy.create_model(
            model,
            LiteLLMParamsBody(
                model=BACKEND,
                api_key="os.environ/OPENAI_API_KEY",
                api_base=None if base is None else f"{base}/v1",
                input_cost_per_token=INPUT_RATE,
                output_cost_per_token=OUTPUT_RATE,
            ),
        )
        resources.defer(lambda: client.proxy.delete_model(model_id))
        team_id: Final = client.proxy.create_team(TeamNewBody(team_alias=f"e2e-spend-surfaces-{marker}"))
        resources.defer(lambda: client.proxy.delete_team(team_id))
        record: Final = client.generate_key_record(
            KeyGenerateBody(team_id=team_id, models=[model], key_alias=f"e2e-spend-surfaces-{marker}")
        )
        resources.defer(lambda: client.proxy.delete_key(record.key))
        assert record.token, "/key/generate answered without the key's token hash"
        token: Final = record.token

        response: Final = unwrap(
            client.proxy.chat(
                record.key,
                ChatBody(
                    model=model,
                    messages=[ChatMessage(role="user", content=f"Reply with one word. {marker}")],
                    max_completion_tokens=128,
                ),
            )
        )
        usage: Final = response.usage
        assert response.id, "successful response must have an ID"
        assert usage is not None and usage.prompt_tokens and usage.completion_tokens, f"no billable usage: {usage}"
        expected: Final = usage.prompt_tokens * INPUT_RATE + usage.completion_tokens * OUTPUT_RATE

        rows: Final = client.proxy.poll_logs_for_request_id(response.id)
        assert len(rows) == 1, f"expected one spend row for {response.id}, saw {len(rows)}: {rows}"
        row: Final = rows[0]
        assert row.api_key == token, f"spend row keyed by {row.api_key}, not the key's token hash {token}"
        assert row.team_id == team_id, f"spend row attributed to team {row.team_id}, not {team_id}"
        assert row.status == "success", f"spend row status {row.status}"

        key_spend: Final = client.poll_key_spend(record.key, minimum=expected * 0.999999)
        team_spend: Final = client.poll_team_spend(team_id, minimum=expected * 0.999999)
        export_row: Final = client.poll_usage_export_row_for_key(
            token, start=started - timedelta(days=1), end=datetime.now(timezone.utc), min_requests=1
        )
        assert export_row is not None, f"/user/daily/activity/aggregated never listed key {token} under api_keys"
        series: Final = _poll_spend_series_for_key(client, token)
        off_team: Final = tuple(labels for labels in series if dict(labels).get(TEAM_LABEL) != team_id)
        assert not off_team, f"{SPEND_METRIC} series for the key carry a team other than {team_id}: {off_team}"

        observed: Final = MappingProxyType(
            {
                "/spend/logs row": row.spend,
                "/key/info spend": key_spend,
                "/team/info spend": team_spend,
                "usage export row (/user/daily/activity/aggregated)": export_row.metrics.spend,
                SPEND_METRIC: sum(series.values()),
            }
        )
        drifted: Final = tuple(surface for surface, spend in observed.items() if not _same_spend(spend, expected))
        assert not drifted, (
            f"response_cost {expected} (usage {usage.prompt_tokens}x{INPUT_RATE} + "
            f"{usage.completion_tokens}x{OUTPUT_RATE}) drifted on {drifted}; every surface: {dict(observed)}"
        )


@dataclass(frozen=True, slots=True)
class LedgerRoute:
    name: str
    provider: Provider
    params: LiteLLMParamsBody


LEDGER_ROUTES: Final = (
    LedgerRoute(
        "gemini",
        Provider.GEMINI,
        LiteLLMParamsBody(
            model=GEMINI_BACKEND,
            api_key="os.environ/GEMINI_API_KEY",
            input_cost_per_token=INPUT_RATE,
            output_cost_per_token=OUTPUT_RATE,
        ),
    ),
    LedgerRoute(
        "vertex_ai",
        Provider.VERTEX_AI,
        LiteLLMParamsBody(
            model=VERTEX_BACKEND,
            vertex_project="os.environ/VERTEXAI_PROJECT",
            vertex_location="global",
            vertex_credentials="os.environ/VERTEXAI_CREDENTIALS",
            input_cost_per_token=INPUT_RATE,
            output_cost_per_token=OUTPUT_RATE,
        ),
    ),
    LedgerRoute(
        "bedrock",
        Provider.BEDROCK,
        LiteLLMParamsBody(
            model=BEDROCK_BACKEND,
            aws_access_key_id="os.environ/AWS_ACCESS_KEY_ID",
            aws_secret_access_key="os.environ/AWS_SECRET_ACCESS_KEY",
            aws_region_name="os.environ/AWS_REGION",
            input_cost_per_token=INPUT_RATE,
            output_cost_per_token=OUTPUT_RATE,
        ),
    ),
    LedgerRoute(
        "azure",
        Provider.AZURE,
        LiteLLMParamsBody(
            model=AZURE_BACKEND,
            api_base="os.environ/AZURE_API_BASE",
            api_key="os.environ/AZURE_API_KEY",
            api_version="v1",
            input_cost_per_token=INPUT_RATE,
            output_cost_per_token=OUTPUT_RATE,
        ),
    ),
)
LEDGER_ROUTE_PARAMS: Final = tuple(
    pytest.param(
        route,
        id=route.name,
        marks=meta(
            Subject(
                domain=Domain.SPEND_BUDGETS,
                providers=(route.provider,),
                models=(route.params.model,),
                mode=Mode.NONSTREAM,
            )
        ),
    )
    for route in LEDGER_ROUTES
)


@dataclass(frozen=True, slots=True)
class LedgerGateway:
    accounting: AccountingGateway
    models: Mapping[str, str]


def _ledger_gateway(tmp_path_factory: pytest.TempPathFactory, *, logs_enabled: bool) -> Iterator[LedgerGateway]:
    marker: Final = unique_marker()
    names: Final = MappingProxyType({route.name: f"e2e-ledger-{route.name}-{marker}" for route in LEDGER_ROUTES})
    with accounting_gateway(tmp_path_factory.mktemp("ledger-accounting"), logs_enabled=logs_enabled) as gateway:
        registrations: Final = gateway.client.proxy.register_models(
            tuple(
                ModelNewBody(model_name=names[route.name], litellm_params=route.params, model_info=ModelInfoBody())
                for route in LEDGER_ROUTES
            ),
            provider_live=True,
        )
        try:
            unregistered: Final = tuple(entry for entry in registrations if isinstance(entry, ModelNotRegistered))
            assert not unregistered, f"priced deployments never became servable: {unregistered}"
            yield LedgerGateway(accounting=gateway, models=names)
        finally:
            for model_id in (entry.model_id for entry in registrations if isinstance(entry, ModelRegistered)):
                gateway.client.proxy.delete_model(model_id)


def _team_with_owner_and_control(client: SpendClient, resources: ResourceManager, model: str) -> Accounts:
    marker: Final = unique_marker()
    team_id: Final = client.proxy.create_team(TeamNewBody(team_alias=f"e2e-ledger-{marker}"))
    resources.defer(lambda: client.proxy.delete_team(team_id))

    def member_with_key(role: str) -> Account:
        user_id: Final = f"e2e-ledger-{role}-{marker}"
        _ = client.create_user(
            email=f"{user_id}@example.com", role="internal_user", user_id=user_id, auto_create_key=False
        )
        resources.defer(lambda: client.delete_user(user_id))
        client.add_team_member(team_id, user_id)
        record: Final = client.generate_key_record(
            KeyGenerateBody(team_id=team_id, user_id=user_id, models=[model], key_alias=user_id)
        )
        resources.defer(lambda: client.proxy.delete_key(record.key))
        assert record.token, "/key/generate answered without the key's token hash"
        return Account(key=record.key, token=record.token, user_id=user_id)

    owner: Final = member_with_key("owner")
    unrelated_team_id: Final = client.proxy.create_team(TeamNewBody(team_alias=f"e2e-ledger-unrelated-{marker}"))
    resources.defer(lambda: client.proxy.delete_team(unrelated_team_id))
    client.add_team_member(unrelated_team_id, owner.user_id)
    return Accounts(
        team_id=team_id, owner=owner, control=member_with_key("control"), unrelated_team_id=unrelated_team_id
    )


def _priced_request(client: SpendClient, key: str, model: str, index: int) -> Charge:
    response: Final = unwrap(
        client.proxy.chat(
            key,
            ChatBody(
                model=model,
                messages=[ChatMessage(role="user", content=f"Reply with one word. {index} {unique_marker()}")],
                max_completion_tokens=128,
            ),
        )
    )
    usage: Final = response.usage
    assert response.id, "successful response must have an ID"
    assert usage is not None and usage.prompt_tokens and usage.completion_tokens, f"no billable usage: {usage}"
    cached: Final = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else None
    assert not (usage.cache_read_input_tokens or usage.cache_creation_input_tokens or cached), (
        f"cache usage is priced at other rates, so these two rates cannot price it: {usage}"
    )
    return Charge(
        request_id=response.id,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        spend=usage.prompt_tokens * INPUT_RATE + usage.completion_tokens * OUTPUT_RATE,
    )


def _assert_two_requests_apply_once(gateway: LedgerGateway, route: LedgerRoute) -> None:
    client: Final = gateway.accounting.client
    database: Final = gateway.accounting.database
    model: Final = gateway.models[route.name]
    resources: Final = ResourceManager(client=client.proxy)
    try:
        accounts: Final = _team_with_owner_and_control(client, resources, model)
        before: Final = read_ledger(database, accounts, frozenset())
        api_before: Final = api_totals(client, accounts)
        charges: Final = tuple(_priced_request(client, accounts.owner.key, model, index) for index in range(2))
        request_ids: Final = frozenset(charge.request_id for charge in charges)
        assert len(request_ids) == len(charges), f"{route.name} responses must carry distinct IDs: {charges}"

        applied: Final = await_applied(client, database, accounts, request_ids)
        undelivered: Final = delivery_problems(applied.deliveries, charges, accounts)
        assert not undelivered, f"{route.name} accounting deliveries: {undelivered}; charges {charges}"
        misattributed: Final = log_problems(
            applied.logs, charges, accounts, logging_enabled=gateway.accounting.logs_enabled
        )
        assert not misattributed, f"{route.name} detailed logs at the applied boundary: {misattributed}"
        ledger_drift: Final = totals_problems(before.totals, applied.totals, charges)
        assert not ledger_drift, f"{route.name} ledger totals in the applied snapshot: {ledger_drift}"

        visible: Final = await_api_totals(client, accounts, api_before, charges)
        api_drift: Final = totals_problems(api_before, visible, charges)
        assert not api_drift, f"{route.name} management API totals: {api_drift}; last read {visible}"
    finally:
        resources.teardown()


@pytest.mark.owned_gateway
class TestLedgerAccountingWithDetailedLogs:
    @pytest.fixture(scope="class")
    def gateway(self, tmp_path_factory: pytest.TempPathFactory) -> Iterator[LedgerGateway]:
        yield from _ledger_gateway(tmp_path_factory, logs_enabled=True)

    @pytest.mark.covers("quota_management.spend_tracking.ledger_accounting.applies_once_with_detailed_logs")
    @pytest.mark.parametrize("route", LEDGER_ROUTE_PARAMS)
    def test_two_priced_requests_charge_their_owners_once_and_log_each(
        self, gateway: LedgerGateway, route: LedgerRoute
    ) -> None:
        _assert_two_requests_apply_once(gateway, route)


@pytest.mark.owned_gateway
class TestLedgerAccountingWithoutDetailedLogs:
    @pytest.fixture(scope="class")
    def gateway(self, tmp_path_factory: pytest.TempPathFactory) -> Iterator[LedgerGateway]:
        yield from _ledger_gateway(tmp_path_factory, logs_enabled=False)

    @pytest.mark.covers("quota_management.spend_tracking.ledger_accounting.applies_once_without_detailed_logs")
    @pytest.mark.parametrize("route", LEDGER_ROUTE_PARAMS)
    def test_two_priced_requests_charge_their_owners_once_without_logs(
        self, gateway: LedgerGateway, route: LedgerRoute
    ) -> None:
        _assert_two_requests_apply_once(gateway, route)
