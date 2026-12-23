import asyncio
from collections.abc import Mapping
from datetime import datetime, time, timezone
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Request

import litellm
import litellm.proxy.proxy_server as ps
from litellm.accounting.projection import project
from litellm.models.budget import BudgetLimit
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.customer_spend import customer_spend_counter
from litellm.proxy.auth.customer_hierarchy_auth import (
    check_customer_hierarchy_windows,
    get_customer_scopes_for_accounting,
    resolve_customer_hierarchy,
)
from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob
from litellm.proxy.common_utils.timezone_utils import BudgetResetSettings, get_budget_window_reset_fields
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.spend_counter_reseed import SpendCounterReseed, recorded_window_spend
from litellm.proxy.hooks.proxy_track_cost_callback import (
    ProxyDBLogger,
    _update_database_and_spend_counters,
    _update_database_and_spend_counters_in_batch,
)
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.spend_tracking.budget_reservation import (
    customer_window_counters,
    estimate_request_max_cost,
    release_budget_reservation,
    reserve_budget_for_request,
)
from litellm.proxy.utils import ProxyLogging
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters.types import parse_customer_window_counter
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.proxy.auth.customer_hierarchy import (
    AppDurationLimit,
    CustomerHierarchyAuth,
    CustomerHierarchyIds,
    CustomerRequestIdentity,
    CustomerScopeAuth,
)
from litellm.types.utils import ModelResponse, Usage
from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

LIMITS: Final = (
    BudgetLimit(budget_duration="1mo", max_budget=10),
    BudgetLimit(budget_duration="12mo", max_budget=100),
)


@pytest.fixture
def accounting_state(monkeypatch):
    backend: Final = FakeSpendCounters()
    writer: Final = DBSpendUpdateWriter()
    prisma: Final = MagicMock()
    prisma.spend_log_transactions = []
    prisma._spend_log_transactions_lock = asyncio.Lock()
    prisma.tool_usage_transactions = []
    prisma._tool_usage_transactions_lock = asyncio.Lock()
    prisma.db.litellm_budgetwindowspend.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr(ps, "spend_counter_store", backend.store())
    monkeypatch.setattr(ps, "proxy_logging_obj", SimpleNamespace(db_spend_update_writer=writer))
    monkeypatch.setattr(ps, "prisma_client", prisma)
    return backend, writer, prisma


class _RustBackend:
    """The Rust spend counter store the ledger's counter step runs on, installed as the proxy's store and read the way
    the tests read the fake."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._store: Final = SpendCounterStore(connect(None).spend_counters())
        monkeypatch.setattr(ps, "spend_counter_store", self._store)

    @property
    def redis(self) -> Mapping[str, float]:
        return self._store.snapshot()


_CUSTOMER_TABLES: Final = MappingProxyType(
    {
        "LiteLLM_CustomerOrganizationTable": "customer_org",
        "LiteLLM_CustomerTeamTable": "customer_team",
        "LiteLLM_CustomerMemberTable": "customer_member",
    }
)


_WINDOW_KEY: Final = ("entity_type", "entity_id", "window_duration")


async def _charged_windows_and_customers(
    writer: DBSpendUpdateWriter, prisma: MagicMock, *, ledger: bool
) -> tuple[list[tuple[str, str, str, float]], list[tuple[str, str, float]]]:
    """What one request charges, read from its stored delivery with the ledger on and from the queues with it off."""
    windows: Final = await writer.window_spend_update_queue.flush_and_get_aggregated_window_spend_transactions()
    queued: Final = await writer.spend_update_queue.flush_all_updates_from_in_memory_queue()
    customers: Final = [
        (item["entity_type"].value, item["entity_id"], item["response_cost"])
        for item in queued
        if item["entity_type"].value in _CUSTOMER_TABLES.values()
    ]
    if not ledger:
        assert all("accounting_payload" not in row for row in prisma.spend_log_transactions)
        return (
            sorted((row["entity_type"], row["entity_id"], row["window_duration"], row["spend"]) for row in windows),
            sorted(customers),
        )
    assert windows == ()
    assert customers == []
    assert len(prisma.spend_log_transactions) == 1
    contributions: Final = project(prisma.spend_log_transactions[0]["accounting_payload"])
    return (
        sorted(
            (*(dict(row.key)[column] for column in _WINDOW_KEY), dict(row.increments)["spend"])
            for row in contributions
            if row.table == "LiteLLM_BudgetWindowSpend"
        ),
        sorted(
            (_CUSTOMER_TABLES[row.table], row.key[0][1], dict(row.increments)["spend"])
            for row in contributions
            if row.table in _CUSTOMER_TABLES
        ),
    )


@pytest.mark.parametrize("scope", ("customer_org", "customer_team", "customer_member"))
def test_calendar_windows_use_exact_timezone_boundary_and_independent_entity(scope):
    settings: Final = BudgetResetSettings(timezone="America/New_York", reset_time_of_day=time(12, 34, 56))
    now: Final = datetime(2026, 11, 13, tzinfo=timezone.utc)
    monthly, annual = customer_window_counters(scope, "member:one/@", LIMITS, now=now, reset_settings=settings)
    assert monthly.window_start == datetime(2026, 11, 1, 17, 34, 56, tzinfo=timezone.utc)
    assert monthly.reset_at == datetime(2026, 12, 1, 17, 34, 56, tzinfo=timezone.utc)
    assert annual.window_start == datetime(2026, 1, 1, 17, 34, 56, tzinfo=timezone.utc)
    assert annual.reset_at == datetime(2027, 1, 1, 17, 34, 56, tzinfo=timezone.utc)
    assert parse_customer_window_counter(monthly.counter_key) == (scope, "member:one/@", "1mo", monthly.window_start)
    other: Final = customer_window_counters(scope, "member:two", LIMITS, now=now, reset_settings=settings)
    assert {monthly.counter_key, annual.counter_key}.isdisjoint(counter.counter_key for counter in other)
    assert LIMITS[0].reset_at is None


def test_shared_template_reset_is_not_advanced_by_a_member():
    expired: Final = BudgetLimit(
        budget_duration="1mo", max_budget=10, reset_at=datetime(2026, 2, 1, tzinfo=timezone.utc)
    )
    november: Final = datetime(2026, 11, 13, tzinfo=timezone.utc)
    first: Final = customer_window_counters("customer_member", "one", (expired,), now=november)
    second: Final = customer_window_counters("customer_member", "two", (expired,), now=november)
    assert first[0].window_start == second[0].window_start == datetime(2026, 11, 1, tzinfo=timezone.utc)
    assert expired.reset_at == datetime(2026, 2, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio
@pytest.mark.parametrize("duration", ("daily", "weekly", "1w", "01h", "1mo", "12mo", "2d"))
async def test_accounting_snapshot_keeps_the_admitted_window_key(duration: str) -> None:
    now: Final = datetime(2026, 11, 2, 1, 30, tzinfo=timezone.utc)
    scope: Final = CustomerScopeAuth(
        key="app",
        entity_id="app",
        budget_limits=(
            AppDurationLimit(budget_duration=duration, max_budget=10),
            BudgetLimit(budget_duration="15m", max_budget=1, reset_at=now),
        ),
    )
    restored: Final = CustomerScopeAuth.model_validate_json(scope.model_dump_json())
    assert restored.model_dump() == scope.model_dump()
    assert customer_window_counters("app", "app", restored.budget_limits, now=now) == customer_window_counters(
        "app", "app", scope.budget_limits, now=now
    )
    assert await ps.customer_accounting_counters(
        CustomerHierarchyIds(app_id="app"), (restored,), started_at=datetime.fromtimestamp(now.timestamp())
    ) == customer_window_counters("app", "app", scope.budget_limits, now=now)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("customer_org", "customer_team", "customer_member"))
async def test_cold_counter_reseeds_exact_scope_without_scanning_logs(accounting_state, scope):
    _, _, prisma = accounting_state
    counter: Final = customer_window_counters(scope, "member:one", LIMITS)[0]
    prisma.db.litellm_budgetwindowspend.find_unique.return_value = SimpleNamespace(
        window_start=counter.window_start, spend=4.0
    )
    assert await SpendCounterReseed.from_db(prisma, counter.counter_key) == 4.0
    prisma.db.litellm_budgetwindowspend.find_unique.assert_awaited_once_with(
        where={
            "entity_type_entity_id_window_duration": {
                "entity_type": scope,
                "entity_id": "member:one",
                "window_duration": "1mo",
            }
        }
    )
    assert not prisma.db.litellm_spendlogs.group_by.called


@pytest.mark.asyncio
async def test_missing_period_is_zero_but_database_failure_remains_unknown(accounting_state):
    _, _, prisma = accounting_state
    counter: Final = customer_window_counters("customer_member", "member", LIMITS)[0]
    assert await SpendCounterReseed.from_db(prisma, counter.counter_key) == 0.0
    prisma.db.litellm_budgetwindowspend.find_unique.side_effect = ConnectionError("unavailable")
    assert await SpendCounterReseed.from_db(prisma, counter.counter_key) is None


@pytest.mark.asyncio
async def test_redis_failure_never_admits_from_incomplete_local_spend(accounting_state):
    backend, _, prisma = accounting_state
    counter: Final = customer_window_counters("customer_member", "member", LIMITS)[0]
    backend.fail = True
    backend.memory[counter.counter_key] = 0.0
    assert (
        await SpendCounterReseed.coalesced_window(
            prisma,
            ps.spend_counter_store,
            counter.counter_key,
            counter.entity_type,
            counter.entity_id,
            counter.window_duration,
            counter.window_start,
        )
        is None
    )
    prisma.db.litellm_budgetwindowspend.find_unique.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger", (False, True))
@pytest.mark.parametrize("disable_logs", (False, True))
@pytest.mark.parametrize("status", ("success", "failure"))
async def test_real_cost_callback_keeps_customer_scalar_and_window_cost_once(
    accounting_state,
    monkeypatch: pytest.MonkeyPatch,
    ledger: bool,
    disable_logs: bool,
    status,
):
    writer, prisma = accounting_state[1:]
    backend: Final = _RustBackend(monkeypatch)
    monkeypatch.setattr(ps, "general_settings", {"use_spend_logs_ledger": ledger})
    monkeypatch.setattr(ps, "disable_spend_logs", disable_logs)
    now: Final = datetime.now(timezone.utc)
    counters: Final = customer_window_counters("customer_member", "member", LIMITS, now=now)
    response: Final = ModelResponse(model="gpt-4o-mini", usage=Usage(prompt_tokens=2, completion_tokens=3))
    prisma.get_request_status.return_value = status
    kwargs: Final = {
        "model": "gpt-4o-mini",
        "call_type": "acompletion",
        "litellm_call_id": "window-cost",
        "litellm_params": {
            "metadata": {
                "status": status,
                "user_api_key_customer_member_id": "member",
                "user_api_key_customer_team_id": "team",
                "user_api_key_customer_org_id": "org",
            }
        },
    }
    assert await _update_database_and_spend_counters_in_batch(
        proxy_logging_obj=ps.proxy_logging_obj,
        spend_writer=writer,
        increment_spend_counters=ps.increment_spend_counters,
        user_api_key=None,
        user_id=None,
        end_user_id=None,
        team_id=None,
        org_id=None,
        kwargs=kwargs,
        completion_response=response,
        start_time=now,
        end_time=now,
        response_cost=0.75,
        budget_reservation=None,
        request_tags=None,
        model_access_groups=None,
        project_id=None,
        customer_counters=counters,
    )
    await drain_logging_tasks()
    assert tuple(backend.redis[counter.counter_key] for counter in counters) == (0.75, 0.75)
    windows, customers = await _charged_windows_and_customers(writer, prisma, ledger=ledger)
    assert windows == [("customer_member", "member", "12mo", 0.75), ("customer_member", "member", "1mo", 0.75)]
    assert customers == [
        ("customer_member", "member", 0.75),
        ("customer_org", "org", 0.75),
        ("customer_team", "team", 0.75),
    ]


@pytest.mark.asyncio
async def test_outer_callback_resolves_cached_hierarchy_into_accounting(
    accounting_state, monkeypatch: pytest.MonkeyPatch
):
    writer, prisma = accounting_state[1:]
    backend: Final = _RustBackend(monkeypatch)
    cache: Final = UserApiKeyCache()
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="org",
        customer_member_id="member",
        scopes=(
            CustomerScopeAuth(key="customer_org", entity_id="org"),
            CustomerScopeAuth(key="customer_member", entity_id="member", budget_limits=LIMITS),
        ),
    )
    await cache.async_set_cache(key=AuthObject.customer_member("member"), value=hierarchy)
    monkeypatch.setattr(ps, "user_api_key_cache", cache)
    monkeypatch.setattr(ps, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(ps, "disable_spend_logs", True)
    now: Final = datetime.now(timezone.utc)
    assert await _update_database_and_spend_counters(
        proxy_logging_obj=ps.proxy_logging_obj,
        spend_writer=writer,
        increment_spend_counters=ps.increment_spend_counters,
        user_api_key=None,
        user_id=None,
        end_user_id=None,
        team_id=None,
        org_id=None,
        kwargs={
            "model": "gpt-4o-mini",
            "call_type": "acompletion",
            "litellm_call_id": "resolved-cost",
            "litellm_params": {
                "metadata": {"user_api_key_customer_org_id": "org", "user_api_key_customer_member_id": "member"}
            },
        },
        completion_response=ModelResponse(model="gpt-4o-mini", usage=Usage(prompt_tokens=2, completion_tokens=3)),
        start_time=now,
        end_time=now,
        response_cost=0.75,
        budget_reservation=None,
    )
    counters: Final = customer_window_counters("customer_member", "member", LIMITS)
    assert tuple(backend.redis[counter.counter_key] for counter in counters) == (0.75, 0.75)
    assert len(prisma.spend_log_transactions) == 1
    windows: Final = tuple(
        row
        for row in project(prisma.spend_log_transactions[0]["accounting_payload"])
        if row.table == "LiteLLM_BudgetWindowSpend"
    )
    assert len(windows) == 2
    prisma.db.litellm_customermembertable.find_unique.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("moved_member", (False, True))
async def test_accounting_retains_stamped_parent_ids(accounting_state, moved_member):
    _, _, prisma = accounting_state
    cache: Final = UserApiKeyCache()
    if moved_member:
        await cache.async_set_cache(
            key=AuthObject.customer_member("member"),
            value=CustomerHierarchyAuth(
                customer_org_id="new-org",
                customer_team_id="new-team",
                customer_member_id="member",
                scopes=(
                    CustomerScopeAuth(key="customer_org", entity_id="new-org", budget_limits=LIMITS),
                    CustomerScopeAuth(key="customer_team", entity_id="new-team", budget_limits=LIMITS),
                    CustomerScopeAuth(key="customer_member", entity_id="member", budget_limits=LIMITS),
                ),
            ),
        )
    record: Final = SimpleNamespace(
        model_dump=lambda: {
            "spend": 1.0,
            "budget": {"budget_limits": [limit.model_dump() for limit in LIMITS]},
        }
    )
    prisma.db.litellm_customerorganizationtable.find_unique = AsyncMock(return_value=record)
    prisma.db.litellm_customerteamtable.find_unique = AsyncMock(return_value=record)
    scopes: Final = await get_customer_scopes_for_accounting(
        CustomerHierarchyIds("org", "team" if moved_member else None, "member" if moved_member else None),
        prisma,
        cache,
    )
    assert {scope.entity_id for scope in scopes} == ({"org", "team", "member"} if moved_member else {"org"})
    expected: Final = tuple(limit.model_dump() for limit in LIMITS)
    assert all(tuple(limit.model_dump() for limit in scope.budget_limits) == expected for scope in scopes)
    prisma.db.litellm_customerorganizationtable.find_unique.assert_awaited_once_with(
        where={"customer_org_id": "org"},
        include={"budget": True},
    )


@pytest.mark.asyncio
async def test_auth_rejects_redis_outage_with_503(accounting_state):
    backend, _, prisma = accounting_state
    backend.fail = True
    counter: Final = customer_window_counters("customer_member", "member", LIMITS)[0]
    backend.memory[counter.counter_key] = 0.0
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="org",
        customer_member_id="member",
        scopes=(CustomerScopeAuth(key="customer_member", entity_id="member", budget_limits=LIMITS),),
    )
    with pytest.raises(ProxyException) as error:
        await check_customer_hierarchy_windows(hierarchy)
    assert error.value.code == "503"


@pytest.mark.asyncio
@pytest.mark.parametrize("member", (False, True))
@pytest.mark.parametrize("ledger", (False, True))
@pytest.mark.parametrize("failure", (False, True))
async def test_admitted_windows_are_charged_during_policy_outage(
    accounting_state, monkeypatch: pytest.MonkeyPatch, member, ledger: bool, failure
):
    writer, prisma = accounting_state[1:]
    backend: Final = _RustBackend(monkeypatch)
    scopes: Final = (
        CustomerScopeAuth(key="customer_org", entity_id="org", budget_limits=LIMITS),
        *(
            (
                CustomerScopeAuth(key="customer_team", entity_id="team", budget_limits=LIMITS),
                CustomerScopeAuth(key="customer_member", entity_id="member", budget_limits=LIMITS),
            )
            if member
            else ()
        ),
    )
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.customer_member("member") if member else AuthObject.customer_org_alias("org-alias"),
        value=CustomerHierarchyAuth(
            customer_org_id="org",
            customer_team_id="team" if member else None,
            customer_member_id="member" if member else None,
            scopes=scopes,
        ),
    )
    for table in (
        prisma.db.litellm_customerorganizationtable,
        prisma.db.litellm_customerteamtable,
        prisma.db.litellm_customermembertable,
    ):
        table.find_unique = AsyncMock(side_effect=ConnectionError("policy database unavailable"))
        table.find_many = AsyncMock(side_effect=ConnectionError("policy database unavailable"))
    monkeypatch.setattr(ps, "general_settings", {"use_spend_logs_ledger": ledger})
    monkeypatch.setattr(ps, "disable_spend_logs", True)
    admitted: Final = await resolve_customer_hierarchy(
        identity=CustomerRequestIdentity(customer_member_id="member")
        if member
        else CustomerRequestIdentity(customer_org_alias="org-alias"),
        prisma_client=prisma,
        user_api_key_cache=cache,
        llm_router=None,
        request_model="gpt-4o-mini",
        route="/chat/completions",
    )
    auth: Final = UserAPIKeyAuth(customer_hierarchy=admitted)
    request_data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]},
        request=Request({"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}),
        user_api_key_dict=auth,
        proxy_config=ps.ProxyConfig(),
        general_settings={},
    )
    monkeypatch.setattr(ps, "user_api_key_cache", UserApiKeyCache())
    now: Final = datetime.now(timezone.utc)
    usage: Final = Usage(prompt_tokens=2, completion_tokens=3)
    prisma.get_request_status.return_value = "failure" if failure else "success"
    if failure:
        await ProxyDBLogger().async_post_call_failure_hook(
            request_data={**request_data, "combined_usage_object": usage, "response_cost": 0.75},
            original_exception=RuntimeError("provider disconnected after billing"),
            user_api_key_dict=auth,
        )
    else:
        assert await _update_database_and_spend_counters(
            proxy_logging_obj=ps.proxy_logging_obj,
            spend_writer=writer,
            increment_spend_counters=ps.increment_spend_counters,
            user_api_key=None,
            user_id=None,
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={
                "model": "gpt-4o-mini",
                "call_type": "acompletion",
                "litellm_call_id": "policy-outage",
                "litellm_params": {"metadata": request_data["metadata"]},
            },
            completion_response=ModelResponse(model="gpt-4o-mini", usage=usage),
            start_time=now,
            end_time=now,
            response_cost=0.75,
            budget_reservation=None,
        )
    await drain_logging_tasks()
    for scope in scopes:
        for counter in customer_window_counters(scope.key, scope.entity_id, LIMITS):
            assert backend.redis[counter.counter_key] == 0.75
    if not ledger:
        assert {scope.key: backend.redis.get(customer_spend_counter(scope)) for scope in scopes} == {
            scope.key: 0.75 for scope in scopes
        }
    windows, customers = await _charged_windows_and_customers(writer, prisma, ledger=ledger)
    assert windows == sorted(
        (scope.key, scope.entity_id, duration, 0.75) for duration in ("1mo", "12mo") for scope in scopes
    )
    assert customers == sorted((scope.key, scope.entity_id, 0.75) for scope in scopes)


@pytest.mark.asyncio
async def test_a_redis_outage_after_admission_still_queues_the_customer_and_window_spend(
    accounting_state: tuple[FakeSpendCounters, DBSpendUpdateWriter, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, writer, prisma = accounting_state
    monkeypatch.setattr(ps, "general_settings", {})
    monkeypatch.setattr(ps, "disable_spend_logs", False)
    now: Final = datetime.now(timezone.utc)
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="org",
        scopes=(CustomerScopeAuth(key="customer_org", entity_id="org", budget_limits=LIMITS),),
    )
    backend.fail = True

    _ = await _update_database_and_spend_counters_in_batch(
        proxy_logging_obj=ps.proxy_logging_obj,
        spend_writer=writer,
        increment_spend_counters=ps.increment_spend_counters,
        user_api_key=None,
        user_id=None,
        end_user_id=None,
        team_id=None,
        org_id=None,
        kwargs={
            "model": "gpt-4o-mini",
            "call_type": "acompletion",
            "litellm_call_id": "redis-outage",
            "litellm_params": {
                "metadata": {
                    "user_api_key_customer_org_id": "org",
                    "user_api_key_customer_hierarchy": hierarchy.model_dump(mode="json"),
                }
            },
        },
        completion_response=ModelResponse(model="gpt-4o-mini", usage=Usage(prompt_tokens=2, completion_tokens=3)),
        start_time=now,
        end_time=now,
        response_cost=0.75,
        budget_reservation=None,
        request_tags=None,
        model_access_groups=None,
        project_id=None,
        customer_counters=customer_window_counters("customer_org", "org", LIMITS, now=now),
    )
    await drain_logging_tasks()

    windows, customers = await _charged_windows_and_customers(writer, prisma, ledger=False)
    assert windows == [("customer_org", "org", "12mo", 0.75), ("customer_org", "org", "1mo", 0.75)]
    assert customers == [("customer_org", "org", 0.75)]


_OUTAGE_NOW: Final = datetime(2026, 11, 13, 12, tzinfo=timezone.utc)
_DAILY_WINDOW: Final = MappingProxyType(
    {"budget_duration": "1d", "max_budget": 10, "reset_at": "2026-11-14T00:00:00+00:00"}
)


def _cached_limits() -> dict[str, object]:
    return {"budget_limits": [dict(_DAILY_WINDOW)], "spend": 0.0}


def _budgeted(entity: str) -> SimpleNamespace:
    return SimpleNamespace(budget_limits=[dict(_DAILY_WINDOW)], spend=0.0, model_dump=lambda: {"id": entity})


async def _queued_window_spend(writer: DBSpendUpdateWriter) -> list[tuple[str, str, str, float]]:
    rows: Final = await writer.window_spend_update_queue.flush_and_get_aggregated_window_spend_transactions()
    return sorted((row["entity_type"], row["entity_id"], row["window_duration"], row["spend"]) for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("limits_cached", (True, False), ids=["cached-limits", "limits-read-from-the-database"])
@pytest.mark.parametrize("outage", ("every-call", "pipelines-only"))
async def test_a_redis_outage_still_queues_every_scope_budget_window(
    accounting_state: tuple[FakeSpendCounters, DBSpendUpdateWriter, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    limits_cached: bool,
    outage: str,
) -> None:
    backend, writer, prisma = accounting_state
    suffix: Final = f"{limits_cached}-{outage}"
    key, team, user = f"hashed-{suffix}", f"team-{suffix}", f"user-{suffix}"
    cache: Final = UserApiKeyCache()
    if limits_cached:
        await cache.async_set_cache(key=AuthObject.virtual_key(key), value=_cached_limits())
        await cache.async_set_cache(key=AuthObject.team(team), value=_cached_limits())
        await cache.async_set_cache(key=AuthObject.user(user), value=_cached_limits())
    prisma.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=_cached_limits())
    prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=_cached_limits())
    prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=_cached_limits())
    monkeypatch.setattr(ps, "user_api_key_cache", cache)
    monkeypatch.setattr(ps, "general_settings", {})
    backend.fail = outage == "every-call"
    backend.fail_pipelines = True

    with pytest.raises(Exception):  # noqa: B017, PT011  # each Redis client raises its own error type
        await ps.increment_spend_counters(
            token=key,
            team_id=team,
            user_id=user,
            response_cost=0.75,
            request_started_at=_OUTAGE_NOW,
            customer_counters=(
                *customer_window_counters("customer_org", "org", LIMITS[:1], now=_OUTAGE_NOW),
                *customer_window_counters("app_customer_org", "app:org", LIMITS[:1], now=_OUTAGE_NOW),
            ),
        )

    assert await _queued_window_spend(writer) == [
        ("app_customer_org", "app:org", "1mo", 0.75),
        ("customer_org", "org", "1mo", 0.75),
        ("key", key, "1d", 0.75),
        ("team", team, "1d", 0.75),
        ("user", user, "1d", 0.75),
    ]


@pytest.mark.asyncio
async def test_a_flush_while_a_cold_window_counter_is_seeded_does_not_count_the_request_twice(
    accounting_state: tuple[FakeSpendCounters, DBSpendUpdateWriter, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, writer, prisma = accounting_state
    key: Final = "hashed-cold-seed"
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(key=AuthObject.virtual_key(key), value=_cached_limits())
    monkeypatch.setattr(ps, "user_api_key_cache", cache)
    monkeypatch.setattr(ps, "general_settings", {})
    flushed: Final[list[tuple[str, str, str, float]]] = []

    async def saved_row_after_a_flush(**_: object) -> SimpleNamespace:
        flushed.extend(await _queued_window_spend(writer))
        return SimpleNamespace(
            window_start=datetime(2026, 11, 13, tzinfo=timezone.utc), spend=4.0 + sum(row[3] for row in flushed)
        )

    prisma.db.litellm_budgetwindowspend.find_unique = AsyncMock(side_effect=saved_row_after_a_flush)
    prisma.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=_budgeted(key))

    await ps.increment_spend_counters(
        token=key, team_id=None, user_id=None, response_cost=0.75, request_started_at=_OUTAGE_NOW
    )

    window_counters: Final = {name: value for name, value in backend.redis.items() if ":window:" in name}
    assert list(window_counters.values()) == [4.75], window_counters
    assert [*flushed, *await _queued_window_spend(writer)] == [("key", key, "1d", 0.75)]


def test_saved_window_start_names_the_counter_until_its_reset_passes():
    settings: Final = BudgetResetSettings(timezone="UTC", reset_time_of_day=time(6, 0))
    created: Final = datetime(2026, 11, 13, 3, tzinfo=timezone.utc)
    limit: Final = BudgetLimit(
        budget_duration="2d",
        max_budget=10,
        reset_at=datetime(2026, 11, 15, 6, tzinfo=timezone.utc),
        window_start=created,
    )
    (current,) = customer_window_counters("customer_org", "org", (limit,), now=created, reset_settings=settings)
    assert current.window_start == created
    assert parse_customer_window_counter(current.counter_key) == ("customer_org", "org", "2d", created)

    after_reset: Final = datetime(2026, 11, 15, 7, tzinfo=timezone.utc)
    unsaved: Final = limit.model_copy(update={"window_start": None})
    assert customer_window_counters(
        "customer_org", "org", (limit,), now=after_reset, reset_settings=settings
    ) == customer_window_counters("customer_org", "org", (unsaved,), now=after_reset, reset_settings=settings)


@pytest.mark.asyncio
@pytest.mark.parametrize("admin_reset_hour", (6, 10), ids=["calendar-reset", "admin-set-off-calendar-reset"])
async def test_reset_job_rollover_keeps_the_customer_counter_already_in_use(admin_reset_hour: int):
    settings: Final = BudgetResetSettings(timezone="UTC", reset_time_of_day=time(6, 0))
    window: Final = BudgetLimit(
        budget_duration="1d", max_budget=10, reset_at=datetime(2026, 11, 13, admin_reset_hour, tzinfo=timezone.utc)
    )
    now: Final = datetime(2026, 11, 13, 11, tzinfo=timezone.utc)
    (before_job,) = customer_window_counters("customer_org", "org", (window,), now=now, reset_settings=settings)
    rolled: Final = await ResetBudgetJob._prepare_window_reset(
        window.model_dump(mode="json"), None, MagicMock(), now, settings
    )
    assert rolled is not None
    after_window: Final = window.model_copy(
        update={"reset_at": rolled.next_reset_at, "window_start": rolled.window_start}
    )
    (after_job,) = customer_window_counters("customer_org", "org", (after_window,), now=now, reset_settings=settings)
    assert after_job.counter_key == before_job.counter_key


def test_saved_customer_start_still_matches_its_spend_row_after_a_cache_rebuild():
    settings: Final = BudgetResetSettings(timezone="UTC", reset_time_of_day=time(6, 0))
    created: Final = datetime(2026, 11, 13, 3, 0, 0, 123456, tzinfo=timezone.utc)
    window: Final = BudgetLimit.model_validate(
        {
            "budget_duration": "2d",
            "max_budget": 10,
            **get_budget_window_reset_fields("2d", settings=settings, now=created),
        }
    )
    (counter,) = customer_window_counters("customer_org", "org", (window,), now=created, reset_settings=settings)
    # Prisma maps DateTime to Postgres timestamp(3), so the spend row keeps the start to the millisecond.
    stored_start: Final = counter.window_start.replace(microsecond=counter.window_start.microsecond // 1000 * 1000)
    row: Final = SimpleNamespace(window_start=stored_start, spend=4.0)
    assert recorded_window_spend(row, "customer_org", counter.window_start) == 4.0
