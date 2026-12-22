import asyncio
import itertools
import json
import sys
import types
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from datetime import time as dt_time
from typing import Any, Dict, Final, List, Optional, TypeVar, cast
from unittest.mock import ANY, AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import httpx
import prisma
import pytest
from pydantic import TypeAdapter
from redis.exceptions import ConnectionError as RedisConnectionError

from litellm.constants import (
    PROXY_BUDGET_RESCHEDULER_MIN_TIME,
    RESET_BUDGET_JOB_BATCH_SIZE,
    RESET_BUDGET_JOB_LOCK_TTL_SECONDS,
    RESET_BUDGET_JOB_NAME,
)
from litellm.proxy._types import BudgetNewRequest, LiteLLM_BudgetTableFull, LiteLLM_VerificationToken, UserAPIKeyAuth
from litellm.proxy.common_utils import reset_budget_job as reset_budget_job_module
from litellm.proxy.common_utils.reset_budget_job import (
    _WINDOW_SOURCES,
    ResetBudgetJob,
    _RowReset,
    _WindowSource,
)
from litellm.proxy.common_utils.timezone_utils import BudgetResetSettings
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.management_endpoints.budget_management_endpoints import update_budget
from litellm.proxy.spend_tracking.budget_reservation import get_budget_window_start
from litellm.proxy.utils import PrismaClient
from litellm.redis.stores.spend_counters import SpendCounterStore, user_window_counter
from litellm.repositories.budget_repository import BudgetRepository
from tests.unit.proxy.db.fake_prisma_engine import engine_call
from tests.unit.proxy.db.db_transaction_queue.lock_store_double import ScriptedClockedLockStore
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters


@pytest.mark.asyncio
@pytest.mark.parametrize("duration,end_month,end_day", (("1d", 11, 2), ("1mo", 12, 1), ("30d", 12, 1)))
async def test_scalar_and_window_resets_do_not_reopen_the_fall_back_allowance(
    duration: str, end_month: int, end_day: int
) -> None:
    zone: Final = ZoneInfo("America/New_York")
    now: Final = datetime(2026, 11, 1, 1, 15, tzinfo=zone, fold=1).astimezone(timezone.utc)
    first_reset: Final = datetime(2026, 11, 1, 1, 30, tzinfo=zone).astimezone(timezone.utc)
    expected: Final = datetime(2026, end_month, end_day, 1, 30, tzinfo=zone).astimezone(timezone.utc)
    settings: Final = BudgetResetSettings(timezone=zone.key, reset_time_of_day=dt_time(1, 30))
    key: Final = LiteLLM_VerificationToken(
        token="dst-key", spend=10.0, max_budget=10.0, budget_duration=duration, budget_reset_at=first_reset
    )
    window: Final = {"budget_duration": duration, "max_budget": 10.0, "reset_at": first_reset.isoformat()}
    store: Final = FakeSpendCounters().store()
    counter: Final = f"spend:key:dst-key:window:{duration}"
    await store.set(counter, 10.0)
    client: Final = MagicMock(spec=PrismaClient)
    client.db = MagicMock()
    client.db.execute_raw = AsyncMock(return_value=1)

    scalar: Final = await ResetBudgetJob._reset_budget_for_key(key, now, settings)
    changed: Final = await _reset_inline_window(window, "dst-key", store, now, settings)

    assert scalar is not None and scalar.spend == 0.0
    assert scalar.budget_reset_at == expected
    assert datetime.fromisoformat(str(changed["reset_at"])) == expected
    assert get_budget_window_start(changed, settings) == first_reset
    await store.set(counter, 10.0)
    repeated: Final = await _reset_inline_window(changed, "dst-key", store, now.replace(minute=30), settings)
    assert repeated == changed
    assert (await store.read(counter))[0] == 10.0


@pytest.mark.parametrize("duration,end_month,end_day", (("1d", 11, 2), ("1mo", 12, 1), ("12mo", 1, 1)))
def test_budget_table_window_uses_the_sweep_clock(duration: str, end_month: int, end_day: int) -> None:
    zone: Final = ZoneInfo("America/New_York")
    now: Final = datetime(2026, 11, 1, 1, 15, tzinfo=zone, fold=1).astimezone(timezone.utc)
    expected: Final = datetime(
        2027 if duration == "12mo" else 2026, end_month, end_day, 1, 30, tzinfo=zone
    ).astimezone(timezone.utc)

    result: Final = ResetBudgetJob._next_window_reset(
        {"budget_duration": duration, "reset_at": "2026-11-01T05:30:00Z"},
        now,
        BudgetResetSettings(timezone=zone.key, reset_time_of_day=dt_time(1, 30)),
    )

    assert result == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reset_at,now",
    (
        ("2027-01-01T00:00:00-05:00", "2027-01-01T04:59:59+00:00"),
        ("2027-01-01T00:00:00+05:45", "2026-12-31T18:14:59+00:00"),
    ),
)
async def test_annual_window_reset_waits_for_the_saved_instant(reset_at: str, now: str) -> None:
    store: Final = FakeSpendCounters().store()
    counter: Final = "spend:key:offset-budget:window:12mo"
    await store.set(counter, 10.0)
    window: Final = {"budget_duration": "12mo", "reset_at": reset_at, "max_budget": 10.0}
    plan: Final = await ResetBudgetJob._prepare_window_reset(
        window,
        counter,
        store,
        datetime.fromisoformat(now),
        BudgetResetSettings(timezone="America/New_York"),
    )

    assert plan is None
    assert (await store.read(counter))[0] == 10.0
    assert window["reset_at"] == reset_at


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_duration", ("1h", "1d", "2d", "7d", "1mo"))
@pytest.mark.parametrize(
    "now,resets",
    ((datetime(2020, 1, 1, 7, 59, 59), False), (datetime(2020, 1, 1, 8, 0, 0), True)),
)
async def test_window_reset_compares_an_offset_reset_at_as_a_utc_instant(
    budget_duration: str, now: datetime, resets: bool
) -> None:
    counter: Final = f"spend:key:offset-budget:window:{budget_duration}"
    counters: Final = FakeSpendCounters(redis={counter: 10.0}, memory={counter: 10.0})
    store: Final = counters.store()
    reset_at: Final = "2020-01-01T00:00:00-08:00"
    window: Final = {"budget_duration": budget_duration, "reset_at": reset_at, "max_budget": 10.0}
    plan: Final = await ResetBudgetJob._prepare_window_reset(
        window,
        counter,
        store,
        now,
        BudgetResetSettings(timezone="America/Los_Angeles"),
    )

    assert (plan is not None) is resets, f"{budget_duration} window due at 08:00Z, swept at {now.isoformat()}Z"
    assert counters.redis == counters.memory == {counter: 10.0}
    assert not any(command.startswith("SET ") for command in counters.commands)
    assert window["reset_at"] == reset_at
    if plan is not None:
        assert plan.next_reset_at > datetime.fromisoformat(reset_at)
        assert (plan.budget_duration, plan.counter) == (budget_duration, (counter, 0.0))


@pytest.mark.asyncio
@pytest.mark.parametrize("today", ["2028-03-01", "2029-03-01"])
@pytest.mark.parametrize("microsecond", (0, 123456))
async def test_annual_reset_persists_the_same_calendar_start_as_admission(  # test-quality-ok: the SQL write is the reset job's observable persistence contract
    today: str,
    microsecond: int,
) -> None:
    client: Final = MagicMock(spec=PrismaClient)
    client.db = MagicMock()
    client.db.execute_raw = AsyncMock(return_value=1)

    with patch("time.time", return_value=datetime.fromisoformat(today).replace(tzinfo=timezone.utc).timestamp()):
        await ResetBudgetJob._roll_window_spend_row(
            prisma_client=client,
            entity_type=reset_budget_job_module.Litellm_EntityType.KEY,
            entity_id="annual-key",
            budget_duration="12mo",
            next_reset_at=datetime(2029, 1, 1, microsecond=microsecond, tzinfo=timezone.utc),
            reset_settings=BudgetResetSettings(),
        )

    assert client.db.execute_raw.await_count == 1
    assert client.db.execute_raw.await_args.args[1:5] == (
        "key",
        "annual-key",
        "12mo",
        datetime(2028, 1, 1, microsecond=microsecond // 1000 * 1000),
    )
    assert get_budget_window_start(
        {"budget_duration": "12mo", "reset_at": datetime(2029, 1, 1, microsecond=microsecond, tzinfo=timezone.utc)}
    ) == client.db.execute_raw.await_args.args[4].replace(tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_hourly_reset_persists_millisecond_window_start() -> None:  # test-quality-ok: the SQL write is the reset job's observable persistence contract
    client: Final = MagicMock(spec=PrismaClient)
    client.db = MagicMock()
    client.db.execute_raw = AsyncMock(return_value=1)

    await ResetBudgetJob._roll_window_spend_row(
        prisma_client=client,
        entity_type=reset_budget_job_module.Litellm_EntityType.KEY,
        entity_id="fractional-key",
        budget_duration="1h",
        next_reset_at=datetime(2026, 11, 15, 5, 48, 2, 123456, tzinfo=timezone.utc),
    )

    assert client.db.execute_raw.await_args.args[1:5] == (
        "key", "fractional-key", "1h", datetime(2026, 11, 15, 4, 48, 2, 123000),
    )


# Mock classes for testing
class MockTable:
    """A single prisma table: records reads/writes and replays canned rows."""

    def __init__(self):
        self.find_many_calls: List[Dict[str, Any]] = []
        self.update_many_calls: List[Dict[str, Any]] = []
        self._find_many_results: List[Any] = []
        self._find_many_error: Optional[tuple[int, Exception]] = None

    def set_find_many_results(self, results: List[Any]):
        self._find_many_results = results

    def set_find_many_error(self, after_reads: int, error: Exception):
        """Fail every read past the first ``after_reads``, the way a connection
        dropping partway through a paged walk does."""
        self._find_many_error = (after_reads, error)

    async def find_many(
        self,
        where: Dict[str, Any],
        order: Optional[Dict[str, str]] = None,
        take: Optional[int] = None,
        include: Optional[Dict[str, bool]] = None,
    ) -> List[Any]:
        """Replays canned rows, honouring the keyset cursor + ``take`` a paged
        caller relies on: without that a paged walk never advances and the
        test would hang instead of failing."""
        if self._find_many_error is not None and len(self.find_many_calls) >= self._find_many_error[0]:
            raise self._find_many_error[1]
        paging = {k: v for k, v in (("order", order), ("take", take)) if v is not None}
        self.find_many_calls.append({"where": where, **paging})
        rows = list(self._find_many_results)
        for field, condition in where.items():
            if isinstance(condition, dict) and "gt" in condition and field != "spend":
                rows = [row for row in rows if getattr(row, field, "") > condition["gt"]]
        for field, direction in (order or {}).items():
            rows.sort(key=lambda row: getattr(row, field, ""), reverse=direction == "desc")
        return rows[:take] if take is not None else rows

    async def update_many(self, where: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
        self.update_many_calls.append({"where": where, "data": data})
        return {"count": 1}


_LINKED_STAMP_TABLES: Final = {
    "LiteLLM_TeamMembership": "team_membership",
    "LiteLLM_VerificationToken": "key",
    "LiteLLM_OrganizationTable": "org",
    "LiteLLM_TagTable": "tag",
    "LiteLLM_ModelAccessGroupBudgetTable": "model_access_group",
    "LiteLLM_ProjectTable": "project",
    "LiteLLM_CustomerOrganizationTable": "customer_org",
}


def _linked_stamp_write(query: str, args: Sequence[object]) -> dict[str, object] | None:
    """The raw statement that starts the period of a tier's unspent linked rows, as the update_many it narrows."""
    if not query.startswith("UPDATE") or "SET budget_period_start = $2::timestamp" not in query:
        return None
    budget_ids, period_start = args
    assert isinstance(budget_ids, list) and isinstance(period_start, str)
    assert "AND spend <= 0" in query
    tier_keys_only = query.endswith(" AND budget_duration IS NULL")
    return {
        "table": _LINKED_STAMP_TABLES[query.split('"')[1]],
        "op": "update_many",
        "where": {
            "budget_id": {"in": budget_ids},
            **({"budget_duration": None} if tier_keys_only else {}),
            "spend": {"lte": 0},
        },
        "data": {"budget_period_start": datetime.fromisoformat(period_start).replace(tzinfo=timezone.utc)},
    }


def _raw_reset_write(query: str, args: Sequence[object]) -> dict[str, object] | None:
    if "CASE WHEN ABS(spend -" not in query:
        return _linked_stamp_write(query, args)
    table, column = {
        "LiteLLM_VerificationToken": ("key", "token"),
        "LiteLLM_UserTable": ("user", "user_id"),
        "LiteLLM_TeamTable": ("team", "team_id"),
    }[query.split('"')[1]]
    identity, reset_at, decrement, expected_reset_at, *_ = args
    assert isinstance(identity, str) and isinstance(reset_at, str) and isinstance(decrement, str)
    assert expected_reset_at is None or isinstance(expected_reset_at, str)
    return {
        "table": table,
        "op": "update_many",
        "where": {
            column: identity,
            "budget_reset_at": datetime.fromisoformat(expected_reset_at).replace(tzinfo=timezone.utc)
            if expected_reset_at is not None
            else None,
        },
        "data": {
            "spend": {"decrement": float(decrement)},
            "budget_reset_at": datetime.fromisoformat(reset_at).replace(tzinfo=timezone.utc),
        },
    }


class MockBatcher:
    """Captures the writes queued on one `db.batch_()` and whether it committed.

    Mirrors prisma's batch ergonomics enough that the reset job's write helpers
    can run against the mock, and keeps `committed` so tests can prove a failed
    cascade persisted nothing.
    """

    def __init__(self):
        self.calls: List[Dict[str, Any]] = []
        self.committed: bool = False

        class _Table:
            def __init__(_self, table_name: str, outer: "MockBatcher"):
                _self._table_name = table_name
                _self._outer = outer

            def _record(_self, op, where, data):
                _self._outer.calls.append({"table": _self._table_name, "op": op, "where": where, "data": data})

            def update(_self, where, data):
                _self._record("update", where, data)

            def update_many(_self, where, data):
                _self._record("update_many", where, data)

        self.litellm_verificationtoken = _Table("key", self)
        self.litellm_usertable = _Table("user", self)
        self.litellm_teamtable = _Table("team", self)
        self.litellm_budgettable = _Table("budget", self)
        self.litellm_teammembership = _Table("team_membership", self)
        self.litellm_organizationtable = _Table("org", self)
        self.litellm_tagtable = _Table("tag", self)
        self.litellm_modelaccessgroupbudgettable = _Table("model_access_group", self)
        self.litellm_projecttable = _Table("project", self)
        self.litellm_endusertable = _Table("enduser", self)
        self.litellm_customerorganizationtable = _Table("customer_org", self)
        self.litellm_customerteamtable = _Table("customer_team", self)
        self.litellm_customermembertable = _Table("customer_member", self)

    def execute_raw(self, query: str, *args: object) -> None:
        self.calls.append(
            _raw_reset_write(query, args) or {"table": "raw", "op": "execute_raw", "query": query, "args": args}
        )

    async def commit(self):
        self.committed = True
        return self.calls


_UNEDITED_TIER: Final = datetime(2025, 1, 1, tzinfo=timezone.utc)


class _DueTierTable:
    """The writer's budget table: every tier asked about is still due, having
    closed as many windows as ``reset_counts`` gives it."""

    def __init__(self, reset_counts: dict[str, int] | None = None):
        self.reset_counts = reset_counts or {}

    async def find_many(self, where: dict[str, Any]) -> list[Any]:
        return [
            types.SimpleNamespace(
                budget_id=budget_id,
                created_at=_UNEDITED_TIER,
                budget_reset_count=self.reset_counts.get(budget_id, 0),
                budget_reset_at=None,
            )
            for budget_id in where["budget_id"]["in"]
        ]


_LINKED_PAGE_TABLES: Final = {
    "LiteLLM_TeamMembership": "litellm_teammembership",
    "LiteLLM_VerificationToken": "litellm_verificationtoken",
    "LiteLLM_OrganizationTable": "litellm_organizationtable",
    "LiteLLM_TagTable": "litellm_tagtable",
    "LiteLLM_ModelAccessGroupBudgetTable": "litellm_modelaccessgroupbudgettable",
    "LiteLLM_ProjectTable": "litellm_projecttable",
    "LiteLLM_CustomerOrganizationTable": "litellm_customerorganizationtable",
}


class MockDB:
    def __init__(self):
        self.litellm_budgettable = _DueTierTable()
        self.litellm_teammembership = MockTable()
        self.litellm_verificationtoken = MockTable()
        self.litellm_endusertable = MockTable()
        self.litellm_organizationtable = MockTable()
        self.litellm_tagtable = MockTable()
        self.litellm_modelaccessgroupbudgettable = MockTable()
        self.litellm_projecttable = MockTable()
        self.litellm_customermembertable = MockTable()
        self.litellm_customerteamtable = MockTable()
        self.litellm_customerorganizationtable = MockTable()
        self.batch_calls: List[Dict[str, Any]] = []
        self.batchers: List[MockBatcher] = []
        self.key_default_tiers: List[str] = []
        self.key_tiers_spent_through: Dict[str, List[str]] = {}
        self.key_customer_lookups_that_succeed: int | None = None
        self.key_customer_lookups = 0
        self.key_customer_lookup_error: BaseException = RuntimeError("daily end user spend is unreadable")
        self.linked_page_reads: List[Dict[str, Any]] = []
        self.key_tier_of: Dict[str, str] = {}
        self.pending_charges: List[tuple[str, str, int]] = []
        self.charges_committed_after_held_read: Dict[int, List[tuple[str, str]]] = {}
        self.held_charge_reads: List[str | None] = []
        self.transaction_starts = 0
        self.deliveries_in_use = False

    def _linked_page(self, query: str, args: Sequence[Any]) -> List[Dict[str, Any]]:
        """One keyset page of a linked table's canned rows past the cursor, carrying the columns the query selects."""
        columns = query.removeprefix("SELECT ").split(" FROM ")[0].split(", ")
        table_name = query.split('"')[1]
        budget_ids, *cursor, limit = args
        table: MockTable = getattr(self, _LINKED_PAGE_TABLES[table_name])
        earlier_reads = sum(read["table"] == table_name for read in self.linked_page_reads)
        if table._find_many_error is not None and earlier_reads >= table._find_many_error[0]:
            raise table._find_many_error[1]
        spent_only = " AND spend <> 0 " in query
        self.linked_page_reads.append(
            {
                "table": table_name,
                "budget_ids": budget_ids,
                "cursor": tuple(cursor),
                "limit": limit,
                "spent_only": spent_only,
            }
        )
        keyset = columns[: len(cursor)]
        rows = sorted(
            (
                row
                for row in table._find_many_results
                if tuple(getattr(row, column, "") for column in keyset) > tuple(cursor)
                and (not spent_only or getattr(row, "spend", 0) not in (0, None))
            ),
            key=lambda row: tuple(getattr(row, column, "") for column in keyset),
        )
        return [{column: getattr(row, column, None) for column in columns} for row in rows[:limit]]

    def _held_charges(self, since: str | None) -> List[Dict[str, Any]]:
        """The pending charges stamped at or after ``since``. A charge listed for this read commits right after it,
        stamped with the oldest transaction start the horizon before the read saw, as a writer still open then is."""
        self.held_charge_reads.append(since)
        visible: Final = [(user, key) for user, key, stamp in self.pending_charges if since is None or stamp >= int(since)]
        self.pending_charges.extend(
            (user, key, self.transaction_starts)
            for user, key in self.charges_committed_after_held_read.get(len(self.held_charge_reads), [])
        )
        return [
            {"user_id": user, "api_keys": sorted({key for owner, key in visible if owner == user})}
            for user in dict.fromkeys(user for user, _ in visible)
        ]

    async def query_raw(self, query: str, *args: Any) -> List[Dict[str, Any]]:
        """Answers the linked-table pages the cache walk reads after a reset, which expiring tiers a key names as
        its ``end_user_budget_id``, which keys each customer's pending deliveries went through, and which tiers
        each customer spent through a key of, delivered or pending."""
        if "ORDER BY" in query and query.split('"')[1] in _LINKED_PAGE_TABLES:
            return self._linked_page(query, args)
        if "pg_stat_activity" in query:
            self.transaction_starts += 1
            return [{"horizon": str(self.transaction_starts)}]
        if "AS deliveries_in_use" in query:
            return [{"deliveries_in_use": self.deliveries_in_use}]
        if "LiteLLM_SpendLogDelivery" in query:
            return self._held_charges(args[0] if args else None)
        assert "metadata->>'end_user_budget_id'" in query, f"Unexpected query_raw call: {query}"
        if "LiteLLM_DailyEndUserSpend" not in query:
            return [{"budget_id": tier} for tier in self.key_default_tiers if tier in args[0]]
        user_ids, closing_tiers, held_users, held_keys = args
        self.key_customer_lookups += 1
        if (
            self.key_customer_lookups_that_succeed is not None
            and self.key_customer_lookups > self.key_customer_lookups_that_succeed
        ):
            raise self.key_customer_lookup_error
        held_tiers: Final = [(user, self.key_tier_of.get(key)) for user, key in zip(held_users, held_keys)]
        return [
            {"user_id": user_id, "budget_id": min(tiers)}
            for user_id in user_ids
            if (
                tiers := [
                    tier
                    for tier in [
                        *self.key_tiers_spent_through.get(user_id, []),
                        *(tier for user, tier in held_tiers if user == user_id),
                    ]
                    if tier in closing_tiers
                ]
            )
        ]

    def batch_(self):
        batcher = MockBatcher()
        self.batchers.append(batcher)
        # Aggregate calls across all batches so tests can assert on cumulative
        # writes. Only committed batches contribute: an abandoned batch writes
        # nothing, exactly as prisma behaves.
        original_commit = batcher.commit

        async def _record_and_commit():
            self.batch_calls.extend(batcher.calls)
            return await original_commit()

        batcher.commit = _record_and_commit  # type: ignore[assignment]
        return batcher


class MockPrismaClient:
    def __init__(self):
        self.data: Dict[str, List[Any]] = {
            "key": [],
            "user": [],
            "team": [],
            "budget": [],
            "enduser": [],
        }
        self.updated_data: Dict[str, List[Any]] = {
            "key": [],
            "user": [],
            "team": [],
            "budget": [],
            "enduser": [],
        }
        self.get_data_calls: List[Dict[str, Any]] = []
        self.db = MockDB()
        self.writer_db = self.db

    async def get_data(self, table_name, query_type, **kwargs):
        self.get_data_calls.append({"table_name": table_name, "query_type": query_type, **kwargs})
        data = self.data.get(table_name, [])

        # Handle specific filtering for budget table queries
        if table_name == "budget" and query_type == "find_all" and "reset_at" in kwargs:
            # Return budgets that need to be reset (simulate expired budgets)
            return [item for item in data if hasattr(item, "budget_reset_at")]

        # Handle specific filtering for enduser table queries
        if table_name == "enduser" and query_type == "find_all" and "budget_id_list" in kwargs:
            budget_id_list = kwargs["budget_id_list"]
            # Return endusers that match the budget IDs
            return [
                item
                for item in data
                if hasattr(item, "litellm_budget_table")
                and hasattr(item.litellm_budget_table, "budget_id")
                and item.litellm_budget_table.budget_id in budget_id_list
            ]

        # Handle key queries with expires and reset_at
        if table_name == "key" and query_type == "find_all" and ("expires" in kwargs or "reset_at" in kwargs):
            return [item for item in data if hasattr(item, "budget_reset_at")]

        return data

    async def update_data(self, query_type, data_list, table_name):
        self.updated_data[table_name] = data_list
        return data_list


class MockProxyLogging:
    class MockServiceLogging:
        async def async_service_success_hook(self, **kwargs):
            pass

        async def async_service_failure_hook(self, **kwargs):
            pass

    def __init__(self):
        self.service_logging_obj = self.MockServiceLogging()


# Test fixtures
@pytest.fixture
def mock_prisma_client():
    return MockPrismaClient()


@pytest.fixture
def mock_proxy_logging():
    return MockProxyLogging()


@pytest.fixture
def reset_budget_job(mock_prisma_client, mock_proxy_logging):
    return ResetBudgetJob(proxy_logging_obj=mock_proxy_logging, prisma_client=mock_prisma_client)


# Helper function to run async tests
async def run_async_test(coro):
    return await coro


_ALREADY_EXPIRED = object()


def _budget_row(
    budget_id: str = "test-budget-1",
    budget_duration: Any = "7d",
    budget_reset_at: Any = _ALREADY_EXPIRED,
    max_budget: float = 10.0,
):
    """An expiring budget tier, shaped like the rows get_data() hands back."""
    now = datetime.now(timezone.utc)
    return type(
        "LiteLLM_BudgetTableFull",
        (),
        {
            "max_budget": max_budget,
            "budget_duration": budget_duration,
            "budget_reset_at": (now - timedelta(hours=1) if budget_reset_at is _ALREADY_EXPIRED else budget_reset_at),
            "budget_id": budget_id,
            "created_at": now - timedelta(days=30),
        },
    )


def _without_window_guard(write: dict[str, Any]) -> dict[str, Any]:
    """An end-user or customer page reset write as its page statement, without the window guard and stamp."""
    page_where, _ = write["where"]["AND"]
    return {
        **write,
        "where": page_where,
        "data": {column: value for column, value in write["data"].items() if column != "spend_reset_window"},
    }


def _page_writes(mock_prisma_client, table: str) -> list[dict[str, Any]]:
    return [_without_window_guard(write) for write in _batch_writes(mock_prisma_client, table)]


def _enduser_writes(mock_prisma_client) -> list[dict[str, Any]]:
    return _page_writes(mock_prisma_client, "enduser")


def _period_start_write(table: str, where: dict[str, Any], period_start: datetime) -> dict[str, Any]:
    return {
        "table": table,
        "op": "update_many",
        "where": {**where, "spend": {"lte": 0}},
        "data": {"budget_period_start": period_start},
    }


def _due_windows(mock_prisma_client, budget_ids: Sequence[str]) -> Mapping[str, str]:
    return asyncio.run(
        BudgetRepository(mock_prisma_client).due_tier_windows(budget_ids, due_before=datetime.now(timezone.utc))
    )


def _batch_writes(mock_prisma_client, table: str, op: str | None = None) -> List[Dict[str, Any]]:
    """Writes that were committed to the DB, optionally narrowed to one op."""
    return [
        call
        for call in mock_prisma_client.db.batch_calls
        if call["table"] == table and (op is None or call["op"] == op)
    ]


# Tests
def test_write_key_reset_updates_skips_none_token_and_still_writes_the_rest(reset_budget_job, mock_prisma_client):
    """A key with token=None must be skipped, not queued as where={"token": None}.

    Queueing a None token makes the prisma batch commit raise and aborts the
    whole batch, silently dropping every key reset that cycle (the #27730
    blast radius this write path exists to prevent).
    """
    reset_at = datetime.now(timezone.utc)
    keys = [
        LiteLLM_VerificationToken(token=None, budget_reset_at=reset_at),
        LiteLLM_VerificationToken(token="tok-ok", budget_reset_at=reset_at),
    ]

    asyncio.run(
        reset_budget_job._write_key_reset_updates(
            updated_keys=[_RowReset(row=k, spend_decrement=(k.spend or 0.0), expected_reset_at=reset_at) for k in keys]
        )
    )

    assert _batch_writes(mock_prisma_client, "key") == [
        {
            "table": "key",
            "op": "update_many",
            "where": {"token": "tok-ok", "budget_reset_at": reset_at, "budget_duration": None},
            "data": {"spend": {"decrement": 0.0}, "budget_reset_at": reset_at, "budget_period_start": reset_at},
        }
    ]


def test_reset_budget_for_key(reset_budget_job, mock_prisma_client):
    # Setup test data with timezone-aware datetime
    now = datetime.now(timezone.utc)
    test_key = type(
        "LiteLLM_VerificationToken",
        (),
        {
            "spend": 100.0,
            "budget_duration": "30d",
            "budget_reset_at": now,
            "id": "test-key-1",
            "token": "tok-key-1",
        },
    )

    mock_prisma_client.data["key"] = [test_key]

    # Run the test
    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    # The reset writes only {spend, budget_reset_at} per row via batch_().
    # Full-row writes would re-detonate the Prisma DataError on rows carrying
    # object_permission_id / budget_limits (see #27730).
    key_writes = [c for c in mock_prisma_client.db.batch_calls if c["table"] == "key"]
    assert len(key_writes) == 1
    write = key_writes[0]
    assert write["where"] == {"token": "tok-key-1", "budget_reset_at": now}
    assert write["data"]["spend"] == {"decrement": 100.0}
    assert write["data"]["budget_reset_at"] > now
    assert set(write["data"].keys()) == {"spend", "budget_reset_at"}


def test_reset_budget_for_key_leaves_lifetime_total_spend_alone(reset_budget_job, mock_prisma_client):
    """A period reset zeroes spend but must neither write nor touch the lifetime total_spend."""
    now = datetime.now(timezone.utc)
    key = LiteLLM_VerificationToken(
        token="tok-key-1", spend=100.0, total_spend=340.0, budget_duration="30d", budget_reset_at=now
    )
    mock_prisma_client.data["key"] = [key]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    (write,) = _batch_writes(mock_prisma_client, "key")
    assert write["data"]["spend"] == {"decrement": 100.0}
    assert "total_spend" not in write["data"]
    assert key.spend == 0.0
    assert key.total_spend == 340.0


def test_reset_budget_for_key_honors_injected_reset_time(mock_prisma_client, mock_proxy_logging):
    """Injected BudgetResetSettings drives the written reset time end to end (DI, no globals).

    Before the configurable-reset-time change this wrote a midnight reset_at (hour 0);
    with noon injected it must write a noon reset_at.
    """
    job = ResetBudgetJob(
        proxy_logging_obj=mock_proxy_logging,
        prisma_client=mock_prisma_client,
        reset_settings=BudgetResetSettings(timezone="UTC", reset_time_of_day=dt_time(12, 0)),
    )
    now = datetime.now(timezone.utc)
    test_key = type(
        "LiteLLM_VerificationToken",
        (),
        {
            "spend": 100.0,
            "budget_duration": "1d",
            "budget_reset_at": now,
            "id": "test-key-noon",
            "token": "tok-noon",
        },
    )
    mock_prisma_client.data["key"] = [test_key]

    asyncio.run(job.reset_budget_for_litellm_keys())

    key_writes = [c for c in mock_prisma_client.db.batch_calls if c["table"] == "key"]
    assert len(key_writes) == 1
    reset_at = key_writes[0]["data"]["budget_reset_at"].astimezone(timezone.utc)
    assert reset_at.hour == 12
    assert reset_at.minute == 0


def test_reset_budget_for_user(reset_budget_job, mock_prisma_client):
    # Setup test data with timezone-aware datetime
    now = datetime.now(timezone.utc)
    test_user = type(
        "LiteLLM_UserTable",
        (),
        {
            "spend": 200.0,
            "budget_duration": "7d",
            "budget_reset_at": now,
            "id": "test-user-1",
            "user_id": "uid-1",
        },
    )

    mock_prisma_client.data["user"] = [test_user]

    # Run the test
    asyncio.run(reset_budget_job.reset_budget_for_litellm_users())

    user_writes = [c for c in mock_prisma_client.db.batch_calls if c["table"] == "user"]
    assert len(user_writes) == 1
    write = user_writes[0]
    assert write["where"] == {"user_id": "uid-1", "budget_reset_at": now}
    assert write["data"]["spend"] == {"decrement": 200.0}
    assert write["data"]["budget_reset_at"] > now
    assert set(write["data"].keys()) == {"spend", "budget_reset_at"}


def test_reset_budget_for_team(reset_budget_job, mock_prisma_client):
    # Setup test data with timezone-aware datetime
    now = datetime.now(timezone.utc)
    test_team = type(
        "LiteLLM_TeamTable",
        (),
        {
            "spend": 500.0,
            "budget_duration": "1mo",
            "budget_reset_at": now,
            "id": "test-team-1",
            "team_id": "tid-1",
        },
    )

    mock_prisma_client.data["team"] = [test_team]

    # Run the test
    asyncio.run(reset_budget_job.reset_budget_for_litellm_teams())

    team_writes = [c for c in mock_prisma_client.db.batch_calls if c["table"] == "team"]
    assert len(team_writes) == 1
    write = team_writes[0]
    assert write["where"] == {"team_id": "tid-1", "budget_reset_at": now}
    assert write["data"]["spend"] == {"decrement": 500.0}
    assert write["data"]["budget_reset_at"] > now
    assert set(write["data"].keys()) == {"spend", "budget_reset_at"}


def test_reset_budget_for_enduser(reset_budget_job, mock_prisma_client):
    """End-user spend is zeroed in its own committed page, then the tier's window advances."""
    now = datetime.now(timezone.utc)
    test_budget = _budget_row(budget_id="test-budget-1", budget_duration="1d", budget_reset_at=now)

    test_enduser = type(
        "LiteLLM_EndUserTable",
        (),
        {
            "spend": 20.0,
            "litellm_budget_table": test_budget,
            "user_id": "test-enduser-1",
            "budget_id": "test-budget-1",
        },
    )

    mock_prisma_client.data["budget"] = [test_budget]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([test_enduser])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _enduser_writes(mock_prisma_client) == [
        _period_start_write("enduser", {"user_id": {"in": ["test-enduser-1"]}}, now),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["test-enduser-1"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": now},
        },
    ]
    assert [batcher.committed for batcher in mock_prisma_client.db.batchers] == [True, True]
    assert [call["table"] for call in mock_prisma_client.db.batchers[0].calls] == ["enduser", "enduser"]
    assert "enduser" not in {call["table"] for call in mock_prisma_client.db.batchers[1].calls}

    budget_writes = _batch_writes(mock_prisma_client, "budget")
    assert len(budget_writes) == 1
    assert budget_writes[0]["where"] == {"budget_id": "test-budget-1"}
    assert budget_writes[0]["data"]["budget_reset_at"] > now
    assert budget_writes[0]["data"]["budget_reset_count"] == {"increment": 1}
    assert budget_writes[0]["data"]["budget_period_start"] == now
    assert set(budget_writes[0]["data"].keys()) == {"budget_reset_at", "budget_period_start", "budget_reset_count"}


def _unlinked_enduser(user_id: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(user_id=user_id, budget_id=None, spend=3.0)


def test_a_key_default_tier_expiring_resets_only_the_unlinked_customers_that_spent_through_its_keys(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.max_end_user_budget_id", None)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="key-tier", budget_duration="1d")]
    mock_prisma_client.db.key_default_tiers = ["key-tier"]
    mock_prisma_client.db.key_tiers_spent_through = {
        "customer-spruce": ["key-tier"],
        "customer-of-another-key": ["other-key-tier"],
    }
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [
            _unlinked_enduser("customer-of-another-key"),
            _unlinked_enduser("customer-of-no-key-tier"),
            _unlinked_enduser("customer-spruce"),
        ]
    )
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.litellm_endusertable.find_many_calls[0]["where"] == {
        "OR": [{"budget_id": {"in": ["key-tier"]}}, {"budget_id": None}],
        "user_id": {"gt": ""},
    }
    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    assert _enduser_writes(mock_prisma_client) == [
        _period_start_write("enduser", {"user_id": {"in": ["customer-spruce"]}}, closed_at),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["customer-spruce"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]
    assert counter_cache.deleted() == {"spend:end_user:customer-spruce", "spend:committed:end_user:customer-spruce"}


def test_a_key_default_tier_expiring_writes_nothing_when_no_unlinked_customer_spent_through_its_keys(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.max_end_user_budget_id", None)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="key-tier", budget_duration="1d")]
    mock_prisma_client.db.key_default_tiers = ["key-tier"]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([_unlinked_enduser("customer-of-another-key")])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _enduser_writes(mock_prisma_client) == []


def _customer_on_the_second_page_with_a_held_charge(
    mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> FakeSpendCounters:
    monkeypatch.setattr("litellm.max_end_user_budget_id", None)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="key-tier", budget_duration="1d")]
    database: Final = mock_prisma_client.db
    database.key_default_tiers = ["key-tier"]
    database.key_tier_of = {"key-on-the-tier": "key-tier"}
    database.litellm_endusertable.set_find_many_results(
        [
            *(_unlinked_enduser(f"customer-a{index:04d}") for index in range(RESET_BUDGET_JOB_BATCH_SIZE)),
            _unlinked_enduser("customer-spruce"),
        ]
    )
    return _make_counter_invalidation_job(monkeypatch)


def _resets_of_customer_spruce(mock_prisma_client) -> list[dict[str, Any]]:
    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    return [
        _period_start_write("enduser", {"user_id": {"in": ["customer-spruce"]}}, closed_at),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["customer-spruce"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]


def test_a_charge_pending_when_the_sweep_starts_resets_its_customer_on_a_later_page_with_one_backlog_read(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    counter_cache: Final = _customer_on_the_second_page_with_a_held_charge(mock_prisma_client, monkeypatch)
    mock_prisma_client.db.pending_charges = [("customer-spruce", "key-on-the-tier", 0)]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _enduser_writes(mock_prisma_client) == _resets_of_customer_spruce(mock_prisma_client)
    assert counter_cache.deleted() == {"spend:end_user:customer-spruce", "spend:committed:end_user:customer-spruce"}
    assert mock_prisma_client.db.held_charge_reads.count(None) == 1


def test_a_charge_committed_after_the_sweep_read_the_backlog_still_resets_its_customer(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    counter_cache: Final = _customer_on_the_second_page_with_a_held_charge(mock_prisma_client, monkeypatch)
    mock_prisma_client.db.charges_committed_after_held_read = {1: [("customer-spruce", "key-on-the-tier")]}

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _enduser_writes(mock_prisma_client) == _resets_of_customer_spruce(mock_prisma_client)
    assert counter_cache.deleted() == {"spend:end_user:customer-spruce", "spend:committed:end_user:customer-spruce"}


def test_a_failed_key_default_lookup_after_the_commit_still_invalidates_the_linked_customers_of_the_page(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.max_end_user_budget_id", None)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="key-tier", budget_duration="1d")]
    mock_prisma_client.db.key_default_tiers = ["key-tier"]
    mock_prisma_client.db.key_tiers_spent_through = {"customer-spruce": ["key-tier"]}
    mock_prisma_client.db.key_customer_lookups_that_succeed = 1
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [
            types.SimpleNamespace(user_id="customer-linked", budget_id="key-tier", spend=3.0),
            _unlinked_enduser("customer-spruce"),
        ]
    )
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.key_customer_lookups == 2
    assert [set(deleted) for deleted in counter_cache.deletes] == [
        {
            "spend:end_user:customer-linked",
            "spend:committed:end_user:customer-linked",
            "spend:end_user:customer-spruce",
            "spend:committed:end_user:customer-spruce",
        },
        {"spend:end_user:customer-linked", "spend:committed:end_user:customer-linked"},
    ]


def test_a_key_default_lookup_cancelled_after_the_commit_cancels_the_sweep(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.max_end_user_budget_id", None)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="key-tier", budget_duration="1d")]
    mock_prisma_client.db.key_default_tiers = ["key-tier"]
    mock_prisma_client.db.key_customer_lookups_that_succeed = 1
    mock_prisma_client.db.key_customer_lookup_error = asyncio.CancelledError()
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([_unlinked_enduser("customer-spruce")])
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert counter_cache.deletes == []


def test_an_expiring_proxy_wide_default_tier_resets_every_unlinked_customer(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.max_end_user_budget_id", "proxy-tier")
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="proxy-tier", budget_duration="1d")]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [_unlinked_enduser("customer-birch"), _unlinked_enduser("customer-spruce")]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert [write["where"]["user_id"] for write in _enduser_writes(mock_prisma_client)] == [
        {"in": ["customer-birch", "customer-spruce"]}
    ] * 2


@pytest.mark.parametrize(
    "proxy_default, key_default_tiers",
    [("other-tier", ["key-tier"]), (None, [])],
    ids=["different-proxy-wide-default", "no-key-names-the-tier"],
)
def test_an_expiring_tier_leaves_unlinked_customers_alone(
    reset_budget_job,
    mock_prisma_client,
    monkeypatch: pytest.MonkeyPatch,
    proxy_default: str | None,
    key_default_tiers: list[str],
) -> None:
    monkeypatch.setattr("litellm.max_end_user_budget_id", proxy_default)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="key-tier", budget_duration="1d")]
    mock_prisma_client.db.key_default_tiers = key_default_tiers

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.litellm_endusertable.find_many_calls[0]["where"] == {
        "budget_id": {"in": ["key-tier"]},
        "user_id": {"gt": ""},
    }


def test_key_default_tiers_are_read_from_the_writer_not_the_replica(
    reset_budget_job, mock_prisma_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replica that has not yet seen a new key would report no key default, and the tier would
    advance past the customers it should have reset."""
    monkeypatch.setattr("litellm.max_end_user_budget_id", None)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="key-tier", budget_duration="1d")]
    writer: Final = MockDB()
    writer.key_default_tiers = ["key-tier"]
    mock_prisma_client.writer_db = writer

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.litellm_endusertable.find_many_calls[0]["where"]["OR"] == [
        {"budget_id": {"in": ["key-tier"]}},
        {"budget_id": None},
    ]


@pytest.mark.parametrize("fetch_order", [("tier-a", "tier-b"), ("tier-b", "tier-a")])
def test_unlinked_customers_ride_the_same_key_default_tier_whatever_order_the_tiers_are_fetched_in(
    rollover_enabled,
    reset_budget_job,
    mock_prisma_client,
    monkeypatch: pytest.MonkeyPatch,
    fetch_order: tuple[str, str],
) -> None:
    """A retried sweep that picked another tier would stamp another window and reset the same customers twice."""
    monkeypatch.setattr("litellm.max_end_user_budget_id", None)
    caps: Final = {"tier-a": 10.0, "tier-b": 20.0}
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id=tier, budget_duration="1d", max_budget=caps[tier]) for tier in fetch_order
    ]
    mock_prisma_client.db.key_default_tiers = ["tier-a", "tier-b"]
    mock_prisma_client.db.key_tiers_spent_through = {"customer-spruce": ["tier-b", "tier-a"]}
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([_unlinked_enduser("customer-spruce")])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert [write["where"]["spend"] for write in _enduser_writes(mock_prisma_client)] == [
        {"lte": 0},
        {"gt": 0, "lte": 10.0},
        {"gt": 10.0},
    ]


def test_enduser_reset_commits_in_pages_before_the_window_advances(reset_budget_job, mock_prisma_client):
    """Regression for #46404: one statement over every end user a tier gates
    reads the whole table and outlives the prisma client's 30s request timeout
    once the table holds millions of rows, so the batch rolls back and
    budget_reset_at never moves. The reset has to land one committed page at a
    time, keyed by user id, with the window advance after the last page."""
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="shared-tier", budget_duration="1d")]
    population: Final = RESET_BUDGET_JOB_BATCH_SIZE * 2 + 3
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [
            types.SimpleNamespace(spend=4.0, user_id=f"cust-{index:06d}", budget_id="shared-tier")
            for index in range(population)
        ]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    batchers: Final = mock_prisma_client.db.batchers
    assert [batcher.committed for batcher in batchers] == [True, True, True, True]
    pages: Final = batchers[:3]
    assert [[call["table"] for call in page.calls] for page in pages] == [["enduser", "enduser"]] * 3
    starts: Final = [_without_window_guard(page.calls[0]) for page in pages]
    statements: Final = [_without_window_guard(page.calls[1]) for page in pages]
    assert [start["where"]["user_id"] for start in starts] == [
        statement["where"]["user_id"] for statement in statements
    ]
    assert [start["where"]["spend"] for start in starts] == [{"lte": 0}] * 3
    assert [len(statement["where"]["user_id"]["in"]) for statement in statements] == [
        RESET_BUDGET_JOB_BATCH_SIZE,
        RESET_BUDGET_JOB_BATCH_SIZE,
        3,
    ]
    assert [statement["where"]["spend"] for statement in statements] == [{"gt": 0}] * 3
    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    assert [statement["data"] for statement in statements] == [{"spend": 0, "budget_period_start": closed_at}] * 3
    assert [start["data"] for start in starts] == [{"budget_period_start": closed_at}] * 3
    assert statements[0]["where"]["user_id"]["in"][0] == "cust-000000"
    assert statements[2]["where"]["user_id"]["in"] == ["cust-001000", "cust-001001", "cust-001002"]
    cascade: Final = batchers[3]
    assert "enduser" not in {call["table"] for call in cascade.calls}
    assert [call["where"] for call in cascade.calls if call["table"] == "budget"] == [{"budget_id": "shared-tier"}]


def test_enduser_page_failure_leaves_the_tier_due(reset_budget_job, mock_prisma_client):
    """A page that fails after earlier pages committed must not advance the
    window, so the tier stays due and the next tick finishes the walk."""
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="shared-tier", budget_duration="1d")]
    endusers: Final = mock_prisma_client.db.litellm_endusertable
    endusers.set_find_many_results(
        [
            types.SimpleNamespace(spend=4.0, user_id=f"cust-{index:06d}", budget_id="shared-tier")
            for index in range(RESET_BUDGET_JOB_BATCH_SIZE + 3)
        ]
    )
    endusers.set_find_many_error(1, RuntimeError("connection reset while paging end users"))

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _batch_writes(mock_prisma_client, "budget") == []
    enduser_writes: Final = _enduser_writes(mock_prisma_client)
    assert [len(write["where"]["user_id"]["in"]) for write in enduser_writes] == [RESET_BUDGET_JOB_BATCH_SIZE] * 2


def test_enduser_page_keeps_each_tier_s_rollover_statements_to_its_own_users(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    """One page can hold end users of several expiring tiers. Each tier's
    zero-then-decrement pair must name only that tier's user ids and its own
    cap, or a 15.0 spend on a 20.0 tier would be carried as 5.0."""
    _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.writer_db.litellm_budgettable = _DueTierTable({"tier-10": 3, "tier-20": 7})
    tier_10_closed: Final = datetime.now(timezone.utc) - timedelta(hours=1)
    tier_20_closed: Final = datetime.now(timezone.utc) - timedelta(hours=2)
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="tier-10", budget_duration="1d", max_budget=10.0, budget_reset_at=tier_10_closed),
        _budget_row(budget_id="tier-20", budget_duration="1d", max_budget=20.0, budget_reset_at=tier_20_closed),
    ]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [
            types.SimpleNamespace(spend=15.0, user_id="cust-a", budget_id="tier-10"),
            types.SimpleNamespace(spend=15.0, user_id="cust-b", budget_id="tier-20"),
            types.SimpleNamespace(spend=25.0, user_id="cust-c", budget_id="tier-10"),
        ]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _enduser_writes(mock_prisma_client) == [
        _period_start_write("enduser", {"user_id": {"in": ["cust-a", "cust-c"]}}, tier_10_closed),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["cust-a", "cust-c"]}, "spend": {"gt": 0, "lte": 10.0}},
            "data": {"spend": 0, "budget_period_start": tier_10_closed},
        },
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["cust-a", "cust-c"]}, "spend": {"gt": 10.0}},
            "data": {"spend": {"decrement": 10.0}, "budget_period_start": tier_10_closed},
        },
        _period_start_write("enduser", {"user_id": {"in": ["cust-b"]}}, tier_20_closed),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["cust-b"]}, "spend": {"gt": 0, "lte": 20.0}},
            "data": {"spend": 0, "budget_period_start": tier_20_closed},
        },
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["cust-b"]}, "spend": {"gt": 20.0}},
            "data": {"spend": {"decrement": 20.0}, "budget_period_start": tier_20_closed},
        },
    ]
    windows: Final = _due_windows(mock_prisma_client, ["tier-10", "tier-20"])
    assert [write["data"]["spend_reset_window"] for write in _batch_writes(mock_prisma_client, "enduser")] == [
        windows["tier-10"],
        windows["tier-10"],
        windows["tier-10"],
        windows["tier-20"],
        windows["tier-20"],
        windows["tier-20"],
    ]


def test_reset_budget_all(reset_budget_job, mock_prisma_client):
    # Setup test data with timezone-aware datetime
    now = datetime.now(timezone.utc)

    # Create test objects for all three types
    test_key = type(
        "LiteLLM_VerificationToken",
        (),
        {
            "spend": 100.0,
            "budget_duration": "30d",
            "budget_reset_at": now,
            "id": "test-key-1",
            "token": "tok-all-1",
        },
    )

    test_user = type(
        "LiteLLM_UserTable",
        (),
        {
            "spend": 200.0,
            "budget_duration": "7d",
            "budget_reset_at": now,
            "id": "test-user-1",
            "user_id": "uid-all-1",
        },
    )

    test_team = type(
        "LiteLLM_TeamTable",
        (),
        {
            "spend": 500.0,
            "budget_duration": "1mo",
            "budget_reset_at": now,
            "id": "test-team-1",
            "team_id": "tid-all-1",
        },
    )

    test_budget = type(
        "LiteLLM_BudgetTable",
        (),
        {
            "max_budget": 500.0,
            "budget_duration": "1d",
            "budget_reset_at": now,
            "budget_id": "test-budget-1",
        },
    )

    test_enduser = type(
        "LiteLLM_EndUserTable",
        (),
        {
            "spend": 20.0,
            "litellm_budget_table": test_budget,
            "user_id": "test-enduser-1",
            "budget_id": "test-budget-1",
        },
    )

    mock_prisma_client.data["key"] = [test_key]
    mock_prisma_client.data["user"] = [test_user]
    mock_prisma_client.data["team"] = [test_team]
    mock_prisma_client.data["budget"] = [test_budget]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([test_enduser])

    # Run the test
    asyncio.run(reset_budget_job.reset_budget())

    # key/user/team rows are written via batch_().<table>.update — verify each
    # one fired exactly once with the narrow {spend, budget_reset_at} payload.
    for table_name, where, decrement in [
        ("key", {"token": "tok-all-1"}, 100.0),
        ("user", {"user_id": "uid-all-1"}, 200.0),
        ("team", {"team_id": "tid-all-1"}, 500.0),
    ]:
        writes = [
            write
            for write in _batch_writes(mock_prisma_client, table_name, op="update_many")
            if "budget_reset_at" in write["where"]
        ]
        assert len(writes) == 1, f"expected 1 {table_name} write, got {len(writes)}"
        assert writes[0]["where"] == {**where, "budget_reset_at": now}
        assert writes[0]["data"]["spend"] == {"decrement": decrement}
        assert set(writes[0]["data"].keys()) == {"spend", "budget_reset_at"}

    # The budget tier's cascade rides the same batch machinery.
    assert _enduser_writes(mock_prisma_client) == [
        _period_start_write("enduser", {"user_id": {"in": ["test-enduser-1"]}}, now),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["test-enduser-1"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": now},
        },
    ]
    assert len(_batch_writes(mock_prisma_client, "budget")) == 1


_LINKED_TABLE_CASES = [
    ("team_membership", {"budget_id": {"in": ["7d-budget-tier"]}}, False),
    (
        "key",
        {
            "budget_id": {"in": ["7d-budget-tier"]},
            "budget_duration": None,
            "spend": {"gt": 0},
        },
        True,
    ),
    ("org", {"budget_id": {"in": ["7d-budget-tier"]}, "spend": {"gt": 0}}, True),
    ("tag", {"budget_id": {"in": ["7d-budget-tier"]}, "spend": {"gt": 0}}, True),
    ("model_access_group", {"budget_id": {"in": ["7d-budget-tier"]}, "spend": {"gt": 0}}, True),
]


@pytest.mark.parametrize(
    "table, expected_where, starts_unspent_rows_alone",
    _LINKED_TABLE_CASES,
    ids=[case[0] for case in _LINKED_TABLE_CASES],
)
def test_budget_table_reset_zeroes_spend_on_every_linked_table(
    reset_budget_job, mock_prisma_client, table, expected_where, starts_unspent_rows_alone
):
    """One expiring tier zeroes spend on every row it gates, and starts the period of the rows with no spend
    without writing their spend. Team memberships keep their one zero over every member, negative spend included,
    which starts every member's period.

    The filters carry real behavior: keys must be narrowed to
    `budget_duration: None` so keys with their own reset schedule aren't
    double-reset by reset_budget_for_litellm_keys(), and the payload must stay
    exactly {"spend": 0} because `total_spend` is a lifetime counter a reset
    may never touch.
    """
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="7d-budget-tier", budget_duration="7d")]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    assert _batch_writes(mock_prisma_client, table, op="update_many") == [
        *([_period_start_write(table, expected_where, closed_at)] if starts_unspent_rows_alone else []),
        {
            "table": table,
            "op": "update_many",
            "where": expected_where,
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]


@pytest.mark.parametrize(
    "table, starts_unspent_rows_alone",
    [(case[0], case[2]) for case in _LINKED_TABLE_CASES],
    ids=[case[0] for case in _LINKED_TABLE_CASES],
)
def test_tiers_that_closed_at_different_times_each_start_their_own_rows_period_at_their_close(
    reset_budget_job, mock_prisma_client, table, starts_unspent_rows_alone
):
    daily_closed: Final = datetime.now(timezone.utc) - timedelta(hours=1)
    weekly_closed: Final = datetime.now(timezone.utc) - timedelta(days=2)
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="daily", budget_duration="1d", budget_reset_at=daily_closed),
        _budget_row(budget_id="weekly", budget_duration="7d", budget_reset_at=weekly_closed),
        _budget_row(budget_id="also-daily", budget_duration="1d", budget_reset_at=daily_closed),
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert [
        (tuple(write["where"]["budget_id"]["in"]), write["data"])
        for write in _batch_writes(mock_prisma_client, table, op="update_many")
    ] == [
        *(
            [
                (("daily", "also-daily"), {"budget_period_start": daily_closed}),
                (("weekly",), {"budget_period_start": weekly_closed}),
            ]
            if starts_unspent_rows_alone
            else []
        ),
        (("daily", "also-daily"), {"spend": 0, "budget_period_start": daily_closed}),
        (("weekly",), {"spend": 0, "budget_period_start": weekly_closed}),
    ]



@pytest.mark.parametrize(
    "deliveries_configured, deliveries_in_use, late_delivery_possible",
    [(False, False, False), (False, True, True), (True, False, True)],
    ids=["no_delivery_possible", "delivery_stored", "ledger_or_gateway_on"],
)
def test_a_tier_reset_starts_and_uncaches_unspent_rows_only_where_a_late_delivery_can_reach_them(
    mock_prisma_client,
    mock_proxy_logging,
    monkeypatch,
    deliveries_configured,
    deliveries_in_use,
    late_delivery_possible,
):
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    budget: Final = _budget_row(budget_id="budget-1")
    mock_prisma_client.data["budget"] = [budget]
    mock_prisma_client.db.deliveries_in_use = deliveries_in_use
    mock_prisma_client.db.litellm_verificationtoken.set_find_many_results(
        [type("Key", (), {"token": token, "spend": spend}) for token, spend in (("sk-spent", 3.0), ("sk-idle", 0.0))]
    )
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [
            type("EndUser", (), {"user_id": "customer-idle", "spend": 0.0, "budget_id": "budget-1"}),
            type("EndUser", (), {"user_id": "customer-spent", "spend": 4.0, "budget_id": "budget-1"}),
        ]
    )
    job: Final = ResetBudgetJob(
        proxy_logging_obj=mock_proxy_logging,
        prisma_client=mock_prisma_client,
        deliveries_configured=lambda: deliveries_configured,
    )

    asyncio.run(job.reset_budget_for_litellm_budget_table())

    unspent_rows_started: Final = {
        write["table"]
        for write in mock_prisma_client.db.batch_calls
        if write.get("data", {}).keys() - {"spend_reset_window"} == {"budget_period_start"}
    }
    assert unspent_rows_started == (
        {"enduser", "key", "org", "tag", "model_access_group", "project", "customer_org"}
        if late_delivery_possible
        else set()
    )
    assert {"spend:key:sk-spent", "spend:end_user:customer-spent"} <= counter_cache.deleted()
    assert ("spend:key:sk-idle" in counter_cache.deleted()) is late_delivery_possible

def _quiet_customer_evictions(monkeypatch):
    """The walk evicts cached hierarchies after each page; the stubbed proxy module has no broadcast channel."""
    _make_counter_invalidation_job(monkeypatch)

    async def _broadcast(keys):
        return None

    monkeypatch.setattr(reset_budget_job_module, "broadcast_evictions", _broadcast)


def _customer_member(
    member_id, spend, template_cap=10.0, override_cap=None, override_duration=None, expires_at=None,
    template_duration="7d",
):
    """A member row as the paged reset reads it: its budget rows included, so the cap it carries over is its own."""
    override = (
        None
        if override_cap is None and override_duration is None
        else types.SimpleNamespace(max_budget=override_cap, budget_duration=override_duration)
    )
    return types.SimpleNamespace(
        customer_member_id=member_id,
        spend=spend,
        budget_id="tier",
        budget=types.SimpleNamespace(max_budget=template_cap, budget_duration=template_duration),
        budget_override_id=None if override is None else f"override-{member_id}",
        budget_override=override,
        budget_override_expires_at=expires_at,
    )


@pytest.mark.parametrize("max_budget", [None, 0.0, 10.0])
def test_uncapped_tier_preserves_customer_spend_but_resets_endusers_and_tags(
    reset_budget_job, mock_prisma_client, monkeypatch, max_budget
):
    _quiet_customer_evictions(monkeypatch)
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="tier", budget_duration="7d", max_budget=max_budget)
    ]
    mock_prisma_client.db.litellm_customermembertable.set_find_many_results(
        [_customer_member("member", 1.0, template_cap=max_budget)]
    )
    mock_prisma_client.db.litellm_customerteamtable.set_find_many_results(
        [
            types.SimpleNamespace(
                **{**vars(_customer_member("member", 1.0, template_cap=max_budget)), "customer_team_id": "team"}
            )
        ]
    )
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [types.SimpleNamespace(user_id="enduser", budget_id="tier", spend=1.0)]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert bool(_batch_writes(mock_prisma_client, "customer_org")) is (max_budget is not None)
    assert bool(_page_writes(mock_prisma_client, "customer_team")) is (max_budget is not None)
    assert bool(_page_writes(mock_prisma_client, "customer_member")) is (max_budget is not None)
    assert _replay_spend_writes(_enduser_writes(mock_prisma_client), 1.0) == 0.0
    assert _replay_spend_writes(_batch_writes(mock_prisma_client, "tag"), 1.0) == 0.0
    assert _batch_writes(mock_prisma_client, "budget")[0]["data"]["budget_reset_at"] is not None


@pytest.mark.parametrize("rollover", [False, True])
@pytest.mark.parametrize("entity", ["team", "member"])
@pytest.mark.parametrize(
    "template_cap,override_cap,override_duration,clock_id,expected_cap",
    [(None, 5.0, None, "tier", 5.0), (10.0, None, "7d", "override-member", 10.0)],
    ids=["template-clock-override-cap", "override-clock-template-cap"],
)
def test_customer_reset_uses_effective_cap_when_clock_tier_is_uncapped(
    reset_budget_job,
    mock_prisma_client,
    monkeypatch,
    rollover,
    entity,
    template_cap,
    override_cap,
    override_duration,
    clock_id,
    expected_cap,
):
    _quiet_customer_evictions(monkeypatch)
    monkeypatch.setattr(reset_budget_job_module.litellm, "budget_rollover", rollover)
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id=clock_id, max_budget=None, budget_duration="1mo" if clock_id == "tier" else "7d")
    ]
    row: Final = _customer_member(
        "member", 12.0, template_cap=template_cap, override_cap=override_cap,
        override_duration=override_duration, template_duration="1mo",
    )
    getattr(mock_prisma_client.db, f"litellm_customer{entity}table").set_find_many_results(
        [types.SimpleNamespace(**{**vars(row), f"customer_{entity}_id": "member"})]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _replay_spend_writes(_page_writes(mock_prisma_client, f"customer_{entity}"), 12.0) == (
        12.0 - expected_cap if rollover else 0.0
    )
    assert _batch_writes(mock_prisma_client, "budget")[0]["data"]["budget_reset_at"] is not None


def test_budget_table_reset_zeroes_customer_hierarchy_rows_on_the_budget_window(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """Customer org, team and member rows carry no reset clock of their own: the
    budget row they point at does. Orgs ride the cascade; teams and members, which
    an aliased request can create without bound, reset one committed page at a time
    before it, selected by their template or by an unexpired override with its own
    window."""
    _quiet_customer_evictions(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="tier", budget_duration="7d")]
    mock_prisma_client.db.litellm_customerteamtable.set_find_many_results(
        [
            types.SimpleNamespace(
                customer_team_id="team-1",
                spend=2.0,
                budget_id="tier",
                budget=types.SimpleNamespace(max_budget=10.0, budget_duration="7d"),
                budget_override_id=None,
                budget_override=None,
                budget_override_expires_at=None,
            )
        ]
    )
    mock_prisma_client.db.litellm_customermembertable.set_find_many_results([_customer_member("member-1", 1.0)])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    assert _batch_writes(mock_prisma_client, "customer_org") == [
        _period_start_write("customer_org", {"budget_id": {"in": ["tier"]}}, closed_at),
        {
            "table": "customer_org",
            "op": "update_many",
            "where": {"budget_id": {"in": ["tier"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]
    assert _page_writes(mock_prisma_client, "customer_team") == [
        _period_start_write("customer_team", {"customer_team_id": {"in": ["team-1"]}}, closed_at),
        {
            "table": "customer_team",
            "op": "update_many",
            "where": {"customer_team_id": {"in": ["team-1"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]
    assert _page_writes(mock_prisma_client, "customer_member") == [
        _period_start_write("customer_member", {"customer_member_id": {"in": ["member-1"]}}, closed_at),
        {
            "table": "customer_member",
            "op": "update_many",
            "where": {"customer_member_id": {"in": ["member-1"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]
    tables_in_commit_order = [{call["table"] for call in batcher.calls} for batcher in mock_prisma_client.db.batchers]
    assert tables_in_commit_order == [{"customer_team"}, {"customer_member"}, tables_in_commit_order[-1]]
    assert {"customer_org", "budget"} <= tables_in_commit_order[-1]
    assert not {"customer_team", "customer_member"} & tables_in_commit_order[-1]
    (member_read,) = [
        call for call in mock_prisma_client.db.litellm_customermembertable.find_many_calls if "OR" in call["where"]
    ]
    assert member_read["where"]["OR"] == [
        {
            "budget_id": {"in": ["tier"]},
            "OR": [
                {"budget_override_id": None},
                {"budget_override_expires_at": {"lte": ANY}},
                {"budget_override": {"is": {"budget_duration": None}}},
            ],
        },
        {
            "budget_override_id": {"in": ["tier"]},
            "OR": [{"budget_override_expires_at": None}, {"budget_override_expires_at": {"gt": ANY}}],
        },
    ]
    assert member_read["take"] == RESET_BUDGET_JOB_BATCH_SIZE


def test_customer_member_rollover_carries_spend_past_the_members_own_cap(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    """With budget_rollover on, the spend carried into the next window is what exceeds
    the member's effective limit: an unexpired override's max_budget when it sets one,
    the template's otherwise, whichever row owns the reset clock. A $100 template
    with an active $300 limit-only override leaves 250 of spend at zero, not at 150."""
    _quiet_customer_evictions(monkeypatch)
    tier_closed: Final = datetime.now(timezone.utc) - timedelta(hours=1)
    override_closed: Final = datetime.now(timezone.utc) - timedelta(hours=2)
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="tier", budget_duration="7d", max_budget=100.0, budget_reset_at=tier_closed),
        _budget_row(budget_id="override-duration-override", budget_duration="1d", budget_reset_at=override_closed),
    ]
    mock_prisma_client.db.litellm_customermembertable.set_find_many_results(
        [
            _customer_member("template-only", spend=250.0, template_cap=100.0),
            _customer_member("limit-override", spend=250.0, template_cap=100.0, override_cap=300.0),
            _customer_member("duration-override", spend=250.0, template_cap=100.0, override_duration="1d"),
            _customer_member(
                "expired-override",
                spend=250.0,
                template_cap=100.0,
                override_cap=300.0,
                expires_at=datetime.now(timezone.utc) - timedelta(days=1),
            ),
        ]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    writes = [(w["where"], w["data"]) for w in _page_writes(mock_prisma_client, "customer_member")]
    own_clock = {"in": ["duration-override"]}
    template_clock = {"in": ["expired-override", "template-only"]}
    limit_override = {"in": ["limit-override"]}
    assert writes == [
        ({"customer_member_id": own_clock, "spend": {"lte": 0}}, {"budget_period_start": override_closed}),
        (
            {"customer_member_id": own_clock, "spend": {"gt": 0, "lte": 100.0}},
            {"spend": 0, "budget_period_start": override_closed},
        ),
        (
            {"customer_member_id": own_clock, "spend": {"gt": 100.0}},
            {"spend": {"decrement": 100.0}, "budget_period_start": override_closed},
        ),
        ({"customer_member_id": template_clock, "spend": {"lte": 0}}, {"budget_period_start": tier_closed}),
        (
            {"customer_member_id": template_clock, "spend": {"gt": 0, "lte": 100.0}},
            {"spend": 0, "budget_period_start": tier_closed},
        ),
        (
            {"customer_member_id": template_clock, "spend": {"gt": 100.0}},
            {"spend": {"decrement": 100.0}, "budget_period_start": tier_closed},
        ),
        ({"customer_member_id": limit_override, "spend": {"lte": 0}}, {"budget_period_start": tier_closed}),
        (
            {"customer_member_id": limit_override, "spend": {"gt": 0, "lte": 300.0}},
            {"spend": 0, "budget_period_start": tier_closed},
        ),
        (
            {"customer_member_id": limit_override, "spend": {"gt": 300.0}},
            {"spend": {"decrement": 300.0}, "budget_period_start": tier_closed},
        ),
    ]


def test_customer_member_reset_walks_pages_and_commits_each_before_the_cascade(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """A template can govern more members than one statement should carry, so the
    walk pages by member id, commits every page on its own, and only then lets the
    cascade advance the budget window."""
    _quiet_customer_evictions(monkeypatch)
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="tier", budget_duration="7d")]
    mock_prisma_client.db.litellm_customermembertable.set_find_many_results(
        [_customer_member(f"member-{index}", spend=1.0) for index in range(5)]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    pages = [w["where"]["customer_member_id"]["in"] for w in _page_writes(mock_prisma_client, "customer_member")]
    assert pages == [["member-0", "member-1"]] * 2 + [["member-2", "member-3"]] * 2 + [["member-4"]] * 2
    cursors = [
        call["where"]["customer_member_id"]["gt"]
        for call in mock_prisma_client.db.litellm_customermembertable.find_many_calls
    ]
    assert cursors == ["", "member-1", "member-3"]
    assert [batcher.committed for batcher in mock_prisma_client.db.batchers] == [True, True, True, True]
    assert {call["table"] for call in mock_prisma_client.db.batchers[-1].calls} >= {"budget"}


def test_budget_table_reset_evicts_cached_customer_hierarchies_after_commit(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """A member's cached hierarchy holds the org, team and member spend the
    request path checks, so every member a reset touches, directly or through
    its team or org, is evicted once the cascade lands."""
    from litellm.redis.stores.auth_cache import AuthObject

    counter_cache = _make_counter_invalidation_job(monkeypatch)
    broadcasts: list[tuple[str, ...]] = []

    async def _broadcast(keys):
        broadcasts.append(tuple(keys))

    monkeypatch.setattr(reset_budget_job_module, "broadcast_evictions", _broadcast)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="tier", budget_duration="7d")]
    mock_prisma_client.db.litellm_customerorganizationtable.set_find_many_results(
        [types.SimpleNamespace(customer_org_id="org-1", alias="org-alias", spend=3.0, budget_id="tier")]
    )
    mock_prisma_client.db.litellm_customermembertable.set_find_many_results([_customer_member("member-1", 1.0)])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.batchers[-1].committed is True
    evicted = {call.kwargs["key"] for call in counter_cache.user_api_key_cache.async_delete_cache.await_args_list}
    assert AuthObject.customer_member("member-1").key in evicted
    assert AuthObject.customer_member("member-1").key in {key for keys in broadcasts for key in keys}
    assert AuthObject.customer_org_alias("org-alias").key in {key for keys in broadcasts for key in keys}
    descendant_reads = [
        call["where"]
        for call in mock_prisma_client.db.litellm_customermembertable.find_many_calls
        if "parent_org_id" in call["where"]
    ]
    assert descendant_reads == [{"parent_org_id": {"in": ["org-1"]}}]


_POSTGRES_MAX_BIND_VARIABLES: Final = 32767


def _bind_count(where: Dict[str, Any]) -> int:
    """Bind variables one prisma where-clause compiles to: each scalar is one
    placeholder and an ``in`` list contributes one per element."""
    return sum(len(value["in"]) if isinstance(value, dict) and "in" in value else 1 for value in where.values())


@pytest.mark.parametrize("population", [3, 40_000], ids=["small", "over-pg-bind-ceiling"])
def test_enduser_reset_bind_count_does_not_scale_with_population(reset_budget_job, mock_prisma_client, population):
    """Regression for #40564 and #46404.

    Enumerating every dependent user id in one statement put one bind variable
    per end user into a single prepared statement, which past PostgreSQL's
    ceiling could not be parsed at all. Matching on the budget link instead made
    one statement read and update the whole end-user table, which past a few
    million rows outlives the prisma client's 30s request timeout. Paging by
    user id keeps every statement at one page of binds however many end users
    share a tier, and the statements have to cover the whole population.
    """
    budget = _budget_row(budget_id="shared-tier", budget_duration="1d")
    mock_prisma_client.data["budget"] = [budget]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [
            types.SimpleNamespace(spend=1.0, user_id=f"cust-{index:08d}", budget_id="shared-tier")
            for index in range(population)
        ]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    writes = _enduser_writes(mock_prisma_client)
    assert max(_bind_count(write["where"]) for write in writes) <= RESET_BUDGET_JOB_BATCH_SIZE + 1
    assert RESET_BUDGET_JOB_BATCH_SIZE + 1 < _POSTGRES_MAX_BIND_VARIABLES
    assert sorted(user_id for write in writes for user_id in write["where"]["user_id"]["in"]) == [
        f"cust-{index:08d}" for index in range(population) for _statement in ("period start", "zero")
    ]
    assert _batch_writes(mock_prisma_client, "budget")[0]["data"]["budget_reset_at"] is not None


def test_budget_table_reset_writes_nothing_when_no_budget_is_due(reset_budget_job, mock_prisma_client):
    """Nothing due means no transaction is opened at all."""
    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.batchers == []
    assert mock_prisma_client.db.batch_calls == []


def _run_reset_at_fixed_now(job, fixed_now):
    """Run the budget-table reset with `now` pinned for reset-time math."""
    from unittest.mock import patch

    with patch(f"{__name__}._FROZEN_NOW", fixed_now):
        asyncio.run(job.reset_budget_for_litellm_budget_table())


@pytest.mark.parametrize(
    "budget_duration, expected_day, expected_month",
    [
        ("30d", 1, 7),  # 30d → 1st of next month
        ("1mo", 1, 7),  # 1mo → 1st of next month
        ("1d", 16, 6),  # 1d → next midnight (same month)
    ],
    ids=["30d-calendar-month", "1mo-calendar-month", "1d-next-midnight"],
)
def test_budget_reset_at_written_is_calendar_aligned(
    reset_budget_job, mock_prisma_client, budget_duration, expected_day, expected_month
):
    """The advanced budget_reset_at is calendar-aligned, not a sliding
    now + duration offset."""
    fixed_now = datetime(2023, 6, 15, 10, 30, 0, tzinfo=timezone.utc)
    mock_prisma_client.data["budget"] = [
        _budget_row(
            budget_id="test-budget",
            budget_duration=budget_duration,
            budget_reset_at=fixed_now - timedelta(hours=1),
        )
    ]

    _run_reset_at_fixed_now(reset_budget_job, fixed_now)

    writes = _batch_writes(mock_prisma_client, "budget")
    assert len(writes) == 1
    written = writes[0]["data"]["budget_reset_at"]
    assert (written.day, written.month) == (expected_day, expected_month)
    assert (written.hour, written.minute, written.second) == (0, 0, 0)


def test_budget_reset_at_written_for_7d_is_next_monday(reset_budget_job, mock_prisma_client):
    """7d budgets advance to next Monday at midnight."""
    # 2023-06-14 is a Wednesday
    fixed_now = datetime(2023, 6, 14, 10, 30, 0, tzinfo=timezone.utc)
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="test-budget", budget_duration="7d", budget_reset_at=fixed_now - timedelta(hours=1))
    ]

    _run_reset_at_fixed_now(reset_budget_job, fixed_now)

    written = _batch_writes(mock_prisma_client, "budget")[0]["data"]["budget_reset_at"]
    assert (written.day, written.month) == (19, 6)
    assert written.weekday() == 0
    assert written.hour == 0


def test_budget_with_no_duration_gets_no_reset_at_write(reset_budget_job, mock_prisma_client):
    """A tier without a duration has no next window, so its row is left alone
    rather than rewritten with an unchanged value."""
    mock_prisma_client.data["budget"] = [
        _budget_row(
            budget_id="no-duration", budget_duration=None, budget_reset_at=datetime(2023, 6, 20, tzinfo=timezone.utc)
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _batch_writes(mock_prisma_client, "budget") == []


def test_budget_reset_at_written_when_previously_null(reset_budget_job, mock_prisma_client):
    """A tier whose budget_reset_at was never initialized still gets one."""
    fixed_now = datetime(2023, 6, 15, 10, 30, 0, tzinfo=timezone.utc)
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="test-budget", budget_duration="30d", budget_reset_at=None)
    ]

    _run_reset_at_fixed_now(reset_budget_job, fixed_now)

    written = _batch_writes(mock_prisma_client, "budget")[0]["data"]["budget_reset_at"]
    assert (written.day, written.month) == (1, 7)


def test_reset_budget_resets_endusers_with_null_budget_id(reset_budget_job, mock_prisma_client):
    """
    When litellm.max_end_user_budget_id is configured and that budget is
    being reset, end users with budget_id=NULL should also have their spend
    reset.  These users were implicitly created and have no budget_id persisted,
    but are enforced against the default budget in-memory.
    """
    import litellm

    now = datetime.now(timezone.utc)
    default_budget_id = "default-enduser-budget"
    litellm.max_end_user_budget_id = default_budget_id

    # Budget that is due for reset — matches the default end user budget
    test_budget = type(
        "LiteLLM_BudgetTableFull",
        (),
        {
            "max_budget": 50.0,
            "budget_duration": "1d",
            "budget_reset_at": now - timedelta(hours=1),
            "budget_id": default_budget_id,
            "created_at": now - timedelta(days=1),
        },
    )

    # End user WITH explicit budget_id (found by the normal budget_id_list query)
    enduser_with_budget = type(
        "LiteLLM_EndUserTable",
        (),
        {
            "spend": 30.0,
            "litellm_budget_table": test_budget,
            "user_id": "enduser-explicit",
            "budget_id": default_budget_id,
        },
    )

    # End user WITHOUT budget_id (NULL) — should also be reset
    enduser_no_budget_row = type(
        "EndUserRow",
        (),
        {
            "spend": 25.0,
            "user_id": "enduser-implicit",
            "budget_id": None,
            "alias": None,
            "allowed_model_region": None,
            "default_model": None,
            "blocked": False,
            "object_permission_id": None,
            "object_permission": None,
            "litellm_budget_table": None,
            "model_dump": lambda self=None: {
                "spend": 25.0,
                "user_id": "enduser-implicit",
                "blocked": False,
                "alias": None,
                "allowed_model_region": None,
                "default_model": None,
                "litellm_budget_table": None,
                "object_permission_id": None,
                "object_permission": None,
            },
        },
    )

    mock_prisma_client.data["budget"] = [test_budget]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([enduser_with_budget, enduser_no_budget_row])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    # Both end users are zeroed in one page: the linked row on the tier's
    # budget_id and the implicit one whose NULL budget_id stands in for the
    # default tier.
    assert _enduser_writes(mock_prisma_client) == [
        _period_start_write(
            "enduser", {"user_id": {"in": ["enduser-explicit", "enduser-implicit"]}}, test_budget.budget_reset_at
        ),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["enduser-explicit", "enduser-implicit"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": test_budget.budget_reset_at},
        },
    ]

    # The paged reset and the post-commit invalidation walk both cover both
    # branches, so implicitly created customers on the default tier are reset
    # and get their cached spend dropped too.
    find_many_calls = mock_prisma_client.db.litellm_endusertable.find_many_calls
    assert len(find_many_calls) == 2
    for call in find_many_calls:
        assert call["where"]["OR"] == [
            {"budget_id": {"in": [default_budget_id]}},
            {"budget_id": None},
        ]
        assert call["take"] == RESET_BUDGET_JOB_BATCH_SIZE

    litellm.max_end_user_budget_id = None


def test_reset_budget_skips_null_budget_id_endusers_when_default_not_configured(reset_budget_job, mock_prisma_client):
    """
    When litellm.max_end_user_budget_id is NOT configured, end users with
    budget_id=NULL should NOT be fetched or reset.
    """
    import litellm

    now = datetime.now(timezone.utc)
    litellm.max_end_user_budget_id = None

    test_budget = type(
        "LiteLLM_BudgetTableFull",
        (),
        {
            "max_budget": 50.0,
            "budget_duration": "1d",
            "budget_reset_at": now - timedelta(hours=1),
            "budget_id": "some-budget",
            "created_at": now - timedelta(days=1),
        },
    )

    mock_prisma_client.data["budget"] = [test_budget]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    # The invalidation walk must not reach for NULL-budget-id customers: they
    # ride a default tier that is not expiring, so their spend stays put.
    find_many_calls = mock_prisma_client.db.litellm_endusertable.find_many_calls
    assert [call["where"] for call in find_many_calls] == [
        {"budget_id": {"in": ["some-budget"]}, "user_id": {"gt": ""}},
        {"budget_id": {"in": ["some-budget"]}, "user_id": {"gt": ""}},
    ]

    litellm.max_end_user_budget_id = None


def test_reset_budget_skips_null_budget_id_endusers_when_default_not_in_reset_list(
    reset_budget_job, mock_prisma_client
):
    """
    When litellm.max_end_user_budget_id IS configured but the corresponding
    budget is NOT in the budgets-to-reset list (not yet expired), end users
    with budget_id=NULL should NOT be reset.
    """
    import litellm

    now = datetime.now(timezone.utc)
    litellm.max_end_user_budget_id = "default-budget-not-expired"

    # A different budget that IS expiring (not the default one)
    test_budget = type(
        "LiteLLM_BudgetTableFull",
        (),
        {
            "max_budget": 50.0,
            "budget_duration": "1d",
            "budget_reset_at": now - timedelta(hours=1),
            "budget_id": "other-budget",
            "created_at": now - timedelta(days=1),
        },
    )

    mock_prisma_client.data["budget"] = [test_budget]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    # The invalidation walk must not reach for NULL-budget-id customers: they
    # ride a default tier that is not expiring, so their spend stays put.
    find_many_calls = mock_prisma_client.db.litellm_endusertable.find_many_calls
    assert [call["where"] for call in find_many_calls] == [
        {"budget_id": {"in": ["other-budget"]}, "user_id": {"gt": ""}},
        {"budget_id": {"in": ["other-budget"]}, "user_id": {"gt": ""}},
    ]

    litellm.max_end_user_budget_id = None


# ---------------------------------------------------------------------------
# reset_budget_windows (per-key / per-team concurrent window resets)
# ---------------------------------------------------------------------------


def _window_prisma_client() -> MagicMock:
    client: Final = MagicMock()
    client.db.execute_raw = AsyncMock(return_value=1)
    client.db.litellm_budgettable.update = AsyncMock(return_value=None)
    client.tx.return_value.__aenter__.return_value = client.db
    return client


def _make_reset_budget_windows_job(
    monkeypatch,
    key_rows: List[Dict[str, Any]],
    team_rows: List[Dict[str, Any]],
    user_rows: Sequence[Mapping[str, object]] = (),
    budget_rows: Sequence[Mapping[str, object]] = (),
):
    """Build a ResetBudgetJob with a fully-mocked prisma client and a fake
    `litellm.proxy.proxy_server` module exposing a stub `spend_counter_store`.

    Returns (job, prisma_client_mock, spend_counter_cache_mock).
    """
    prisma_client = _window_prisma_client()

    async def fake_query_raw(query: str, *args, **kwargs):
        # Dispatch by table name in the SQL so a single stub covers both calls.
        if '"LiteLLM_VerificationToken"' in query:
            return key_rows
        if '"LiteLLM_TeamTable"' in query:
            return team_rows
        if '"LiteLLM_UserTable"' in query:
            return user_rows
        if '"LiteLLM_BudgetTable"' in query:
            return budget_rows
        raise AssertionError(f"Unexpected query_raw call: {query}")

    prisma_client.db.query_raw = AsyncMock(side_effect=fake_query_raw)
    prisma_client.db.litellm_budgettable.update = AsyncMock(return_value=None)

    # Stub out litellm.proxy.proxy_server so the in-function
    # `from litellm.proxy.proxy_server import spend_counter_store` resolves
    # without importing the real (heavy) module.
    spend_counter_cache = FakeSpendCounters(redis=None)

    fake_module = types.ModuleType("litellm.proxy.proxy_server")
    fake_module.spend_counter_store = spend_counter_cache.store()
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", fake_module)

    job = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=prisma_client)
    return job, prisma_client, spend_counter_cache


def test_reset_budget_windows_uses_is_not_null_filter(monkeypatch):
    """Regression guard for the Prisma client limitation documented in
    RobertCraigie/prisma-client-py#714: `{"not": None}` on a `Json?` column
    raises `MissingRequiredValueError`. We work around it by using `query_raw`
    with `IS NOT NULL`. If someone reverts to the ORM filter, this test fails.
    """
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=[], team_rows=[])

    asyncio.run(job.reset_budget_windows())

    queries = [call.args[0] for call in prisma_client.db.query_raw.await_args_list]
    assert len(queries) == 4, queries
    user_query, key_query, team_query, budget_query = queries
    assert '"LiteLLM_UserTable"' in user_query
    assert "budget_limits IS NOT NULL" in user_query

    assert '"LiteLLM_VerificationToken"' in key_query
    assert "budget_limits IS NOT NULL" in key_query
    assert '"LiteLLM_TeamTable"' in team_query
    assert "budget_limits IS NOT NULL" in team_query
    assert '"LiteLLM_BudgetTable"' in budget_query
    assert "budget_limits IS NOT NULL" in budget_query


def test_reset_budget_windows_resets_expired_user_window(
    monkeypatch: pytest.MonkeyPatch, frozen_reset_clock: datetime
) -> None:
    job, prisma, counters = _make_reset_budget_windows_job(
        monkeypatch,
        key_rows=[],
        team_rows=[],
        user_rows=[
            {
                "user_id": "u",
                "budget_limits": [
                    {"budget_duration": "1h", "max_budget": 5.0, "reset_at": "2000-01-01T01:00:00Z"},
                    {"budget_duration": "30d", "max_budget": 100.0, "reset_at": "2099-01-01T00:00:00Z"},
                ],
            },
        ],
    )
    counters.memory[user_window_counter("u", "1h")] = 5.0
    counters.memory[user_window_counter("u", "30d")] = 10.0
    asyncio.run(job.reset_budget_windows())
    assert counters.memory[user_window_counter("u", "1h")] == 0.0
    assert counters.memory[user_window_counter("u", "30d")] == 10.0
    ((_, row_id, _, payload),) = _window_cas_writes(prisma)
    assert row_id == "u"
    written: Final = json.loads(payload)
    assert written[0]["reset_at"] != "2000-01-01T01:00:00Z"
    assert written[1]["reset_at"] == "2099-01-01T00:00:00Z"


def test_reset_budget_windows_resets_expired_key_window(monkeypatch):
    """A key whose window's `reset_at` has passed gets an update with a new
    `reset_at` in the future, and the in-memory spend counter is cleared."""
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=5)).isoformat() + "Z"

    key_rows = [
        {
            "token": "sk-expired",
            "budget_limits": [{"budget_duration": "1d", "reset_at": expired}],
        }
    ]
    job, prisma_client, spend_counter_cache = _make_reset_budget_windows_job(
        monkeypatch, key_rows=key_rows, team_rows=[]
    )

    asyncio.run(job.reset_budget_windows())

    ((query, row_id, expected, payload),) = _window_cas_writes(prisma_client)
    assert 'WHERE "token" = $1::text' in query
    assert row_id == "sk-expired"
    assert json.loads(expected) == key_rows[0]["budget_limits"]
    written_windows = json.loads(payload)
    assert len(written_windows) == 1
    new_reset_at = datetime.fromisoformat(written_windows[0]["reset_at"].replace("Z", "+00:00")).replace(tzinfo=None)
    assert new_reset_at > now

    # The spend counter for this key+window was cleared.
    assert spend_counter_cache.memory["spend:key:sk-expired:window:1d"] == 0.0


def test_reset_budget_windows_advances_an_expired_customer_budget_window_without_touching_counters(
    monkeypatch: pytest.MonkeyPatch, frozen_reset_clock: datetime,
) -> None:
    now: Final = frozen_reset_clock.replace(tzinfo=None)
    expired: Final = (now - timedelta(minutes=5)).isoformat() + "Z"
    upcoming: Final = (now + timedelta(hours=5)).isoformat() + "Z"
    budget_rows: Final = [
        {
            "budget_id": "shared-template",
            "budget_limits": [
                {"budget_duration": "2d", "max_budget": 10, "reset_at": expired},
                {"budget_duration": "5h", "max_budget": 1, "reset_at": upcoming},
            ],
        }
    ]
    job, prisma_client, spend_counter_cache = _make_reset_budget_windows_job(
        monkeypatch, key_rows=[], team_rows=[], budget_rows=budget_rows
    )

    asyncio.run(job.reset_budget_windows())

    ((_, row_id, expected, payload),) = _window_cas_writes(prisma_client)
    assert row_id == "shared-template"
    assert json.loads(expected) == budget_rows[0]["budget_limits"]
    advanced, untouched = json.loads(payload)
    assert datetime.fromisoformat(advanced["reset_at"].replace("Z", "+00:00")).replace(tzinfo=None) > now
    assert untouched["reset_at"] == upcoming
    assert spend_counter_cache.memory == {}
    assert _window_spend_rolls(prisma_client) == []


def _window_spend_rolls(prisma_client):
    return [
        call.args
        for call in prisma_client.db.execute_raw.await_args_list
        if "LiteLLM_BudgetWindowSpend" in call.args[0]
    ]


def _window_cas_writes(prisma_client: MagicMock) -> tuple[tuple[str, str, str, str], ...]:
    return tuple(
        call.args
        for call in prisma_client.db.execute_raw.await_args_list
        if "SET budget_limits =" in call.args[0]
    )


@pytest.mark.parametrize("source", _WINDOW_SOURCES[:3], ids=("user", "key", "team"))
@pytest.mark.parametrize("invalid_duration", [None, "unrecognized"])
def test_invalid_window_metadata_does_not_block_its_valid_sibling(
    source: _WindowSource, frozen_reset_clock: datetime, invalid_duration: str | None,
) -> None:
    malformed: Final = {
        "max_budget": 10, "reset_at": "2000-01-01T00:00:00Z",
        **({"budget_duration": invalid_duration} if invalid_duration is not None else {}),
    }
    windows: Final = [malformed, {**malformed, "budget_duration": "1d"}]
    client: Final = _window_prisma_client()
    client.db.query_raw = AsyncMock(return_value=[{source.id_column: "owner", "budget_limits": windows}])
    assert source.counters is not None
    counter: Final = source.counters[1]("owner", "1d")
    counters: Final = FakeSpendCounters(redis=None, memory={counter: 8.0})
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(job._reset_window_page(source, "", frozen_reset_clock, counters.store()))

    ((_, _, _, payload),) = _window_cas_writes(client)
    written: Final = json.loads(payload)
    assert {**written[0], "reset_at": malformed["reset_at"]} == malformed
    if invalid_duration is None:
        assert written[0] == malformed
    else:
        assert datetime.fromisoformat(written[0]["reset_at"]) > frozen_reset_clock
    assert datetime.fromisoformat(written[1]["reset_at"]) > frozen_reset_clock
    assert counters.memory == {
        counter: 0.0,
        **({source.counters[1]("owner", invalid_duration): 0.0} if invalid_duration is not None else {}),
    }
    assert _window_spend_rolls(client)[0][3] == ("1d",)


def test_reset_budget_windows_rolls_the_key_window_spend_row(monkeypatch):
    """The maintained per-window total has to start the new window at zero
    alongside the counter, or enforcement keeps reading the old window's spend."""
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=5)).isoformat() + "Z"

    key_rows = [
        {
            "token": "sk-expired",
            "budget_limits": [{"budget_duration": "1d", "reset_at": expired}],
        }
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])

    asyncio.run(job.reset_budget_windows())

    rolls = _window_spend_rolls(prisma_client)
    assert len(rolls) == 1
    query, entity_type, entity_id, durations, starts, _updated_at = rolls[0]
    assert (entity_type, entity_id, durations) == ("key", "sk-expired", ("1d",))
    assert "spend = 0" in " ".join(query.split())

    written_windows = json.loads(_window_cas_writes(prisma_client)[0][3])
    new_window_start = datetime.fromisoformat(starts[0]).replace(tzinfo=None)
    assert new_window_start == (now - timedelta(minutes=5)).replace(microsecond=0)
    assert datetime.fromisoformat(written_windows[0]["window_start"]).replace(tzinfo=None) == new_window_start


def test_reset_budget_windows_roll_is_conditional_on_an_older_stored_window(monkeypatch):
    """Another pod may already have rolled the row; clobbering it would drop
    spend that landed under the new window."""
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=5)).isoformat() + "Z"

    key_rows = [
        {
            "token": "sk-expired",
            "budget_limits": [{"budget_duration": "1d", "reset_at": expired}],
        }
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])

    asyncio.run(job.reset_budget_windows())

    query = " ".join(_window_spend_rolls(prisma_client)[0][0].split())
    assert "AND stored.window_start < pending.window_start" in query


def test_reset_budget_windows_rolls_the_team_window_spend_row(monkeypatch):
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=1)).isoformat() + "Z"

    team_rows = [
        {
            "team_id": "team-expired",
            "budget_limits": [{"budget_duration": "30d", "reset_at": expired}],
        }
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=[], team_rows=team_rows)

    asyncio.run(job.reset_budget_windows())

    rolls = _window_spend_rolls(prisma_client)
    assert len(rolls) == 1
    assert rolls[0][1:4] == ("team", "team-expired", ("30d",))


def test_reset_budget_windows_does_not_roll_an_unexpired_window(monkeypatch):
    now = datetime.utcnow()
    future = (now + timedelta(hours=1)).isoformat() + "Z"

    key_rows = [
        {
            "token": "sk-future",
            "budget_limits": [{"budget_duration": "1d", "reset_at": future}],
        }
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])

    asyncio.run(job.reset_budget_windows())

    assert _window_spend_rolls(prisma_client) == []


def test_reset_budget_windows_rolls_only_the_expired_window_of_a_key(monkeypatch):
    now = datetime.utcnow()
    key_rows = [
        {
            "token": "sk-mixed",
            "budget_limits": [
                {"budget_duration": "1d", "reset_at": (now - timedelta(minutes=5)).isoformat() + "Z"},
                {"budget_duration": "30d", "reset_at": (now + timedelta(days=2)).isoformat() + "Z"},
            ],
        }
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])

    asyncio.run(job.reset_budget_windows())

    rolls = _window_spend_rolls(prisma_client)
    assert [roll[3] for roll in rolls] == [("1d",)]


def test_window_spend_roll_failure_aborts_transaction_without_resetting_counter(monkeypatch, frozen_reset_clock):
    now = frozen_reset_clock.replace(tzinfo=None)
    expired = (now - timedelta(minutes=5)).isoformat() + "Z"

    key_rows = [
        {
            "token": "sk-expired",
            "budget_limits": [{"budget_duration": "1d", "reset_at": expired}],
        }
    ]
    job, prisma_client, spend_counter_cache = _make_reset_budget_windows_job(
        monkeypatch, key_rows=key_rows, team_rows=[]
    )
    counter: Final = "spend:key:sk-expired:window:1d"
    spend_counter_cache.memory[counter] = 12.0
    prisma_client.db.execute_raw = AsyncMock(side_effect=(1, RuntimeError("roll failed")))

    asyncio.run(job.reset_budget_windows())

    assert len(_window_cas_writes(prisma_client)) == 1
    assert len(_window_spend_rolls(prisma_client)) == 1
    prisma_client.tx.return_value.__aexit__.assert_awaited_once_with(RuntimeError, ANY, ANY)
    assert spend_counter_cache.memory[counter] == 12.0


@pytest.mark.asyncio
@pytest.mark.parametrize("source", _WINDOW_SOURCES, ids=("user", "key", "team", "budget"))
async def test_repeated_window_cas_conflicts_stop_without_rolling_spend_or_resetting_counters(
    source: _WindowSource, frozen_reset_clock: datetime
) -> None:
    client: Final = _window_prisma_client()
    windows: Final = ({"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": 10.0},)
    counter: Final = source.counters[1]("racing", "1h") if source.counters else "unrelated"
    counters: Final = FakeSpendCounters(redis={counter: 12.0}, memory={counter: 12.0})
    client.db.execute_raw.return_value = 0
    client.db.query_raw = AsyncMock(return_value=[{"budget_limits": windows}])
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(source, "racing", windows, frozen_reset_clock, counters.store())

    assert len(_window_cas_writes(client)) == 3
    assert client.db.query_raw.await_count == 2
    assert _window_spend_rolls(client) == []
    assert counters.redis == counters.memory == {counter: 12.0}
    assert not any(command.startswith("SET ") for command in counters.commands)
    assert all(json.loads(write[2]) == list(windows) for write in _window_cas_writes(client))


@pytest.mark.asyncio
@pytest.mark.parametrize("source", _WINDOW_SOURCES, ids=("user", "key", "team", "budget"))
async def test_window_cas_retry_uses_fresh_limits_and_preserves_removed_and_unexpired_counters(
    source: _WindowSource, frozen_reset_clock: datetime, rollover_enabled: None
) -> None:
    client: Final = _window_prisma_client()
    windows: Final = (
        {"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": 10.0},
        {"budget_duration": "1d", "reset_at": "2024-06-15T00:00:00Z", "max_budget": 100.0},
    )
    fresh: Final = (
        {**windows[1], "max_budget": 80.0},
        {"budget_duration": "30d", "reset_at": "2099-01-01T00:00:00Z", "max_budget": 200.0},
    )
    removed, reset, added = (
        source.counters[1]("racing", duration) if source.counters else f"unrelated:{duration}"
        for duration in ("1h", "1d", "30d")
    )
    counters: Final = FakeSpendCounters(redis=None, memory={removed: 12.0, reset: 100.0, added: 30.0})
    client.db.execute_raw.side_effect = (0, 1, 1)
    client.db.query_raw = AsyncMock(return_value=[{"budget_limits": json.dumps(fresh)}])
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(source, "racing", windows, frozen_reset_clock, counters.store())

    original_write, retry = _window_cas_writes(client)
    assert json.loads(original_write[2]) == list(windows)
    assert json.loads(retry[2]) == list(fresh)
    updated: Final = json.loads(retry[3])
    assert updated == [
        {**fresh[0], "reset_at": updated[0]["reset_at"], "window_start": "2024-06-15T00:00:00+00:00"}, fresh[1]
    ]
    assert datetime.fromisoformat(updated[0]["reset_at"]) > frozen_reset_clock
    assert [roll[3] for roll in _window_spend_rolls(client)] == ([("1d",)] if source.counters else [])
    assert counters.memory == {removed: 12.0, reset: 20.0 if source.counters else 100.0, added: 30.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", _WINDOW_SOURCES, ids=("user", "key", "team", "budget"))
@pytest.mark.parametrize("fresh", ([], [{"budget_limits": None}], [{"budget_limits": []}]),
    ids=("deleted", "null", "empty"))
async def test_window_reset_does_not_restore_concurrently_removed_limits(
    source: _WindowSource, fresh: Sequence[Mapping[str, object]], frozen_reset_clock: datetime,
) -> None:
    client: Final = _window_prisma_client()
    windows: Final = ({"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": 10.0},)
    counters: Final = FakeSpendCounters(redis={}, memory={})
    client.db.execute_raw.return_value = 0
    client.db.query_raw = AsyncMock(return_value=fresh)
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(source, "removed", windows, frozen_reset_clock, counters.store())

    assert len(_window_cas_writes(client)) == 1
    assert client.db.query_raw.await_count == 1
    assert _window_spend_rolls(client) == []
    assert counters.redis == counters.memory == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_fails", (False, True), ids=("commit", "commit-failure"))
async def test_window_counter_changes_only_after_successful_commit(
    frozen_reset_clock: datetime, commit_fails: bool, rollover_enabled: None
) -> None:
    client: Final = _window_prisma_client()
    source: Final = _WINDOW_SOURCES[1]
    assert source.counters is not None
    counter: Final = source.counters[1]("ordered", "1h")
    counters: Final = FakeSpendCounters(redis={counter: 150.0}, memory={counter: 150.0})
    windows: Final = (
        {"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": 100.0},
        {"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": 30.0},
    )
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    @asynccontextmanager
    async def transaction() -> AsyncIterator[MagicMock]:
        yield client.db
        assert counters.redis == counters.memory == {counter: 150.0}
        if commit_fails:
            raise RuntimeError("commit failed")

    client.tx.side_effect = transaction
    operation: Final = job._reset_window_row(
        source, "ordered", windows, frozen_reset_clock, counters.store(),
    )
    if commit_fails:
        with pytest.raises(RuntimeError, match="commit failed"):
            await operation
    else:
        await operation

    assert len(_window_cas_writes(client)) == len(_window_spend_rolls(client)) == 1
    assert counters.redis == counters.memory == {counter: 150.0 if commit_fails else 20.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", _WINDOW_SOURCES[:3], ids=("user", "key", "team"))
@pytest.mark.parametrize(
    "caps,carried_spend",
    (((100.0, 30.0), 20.0), ((30.0, 100.0), 20.0), ((200.0, 30.0), 0.0)),
    ids=("100-then-30", "30-then-100", "200-then-30"),
)
@pytest.mark.parametrize("rollover", (True, False), ids=("rollover", "no-rollover"))
async def test_duplicate_due_windows_apply_each_cap_to_the_shared_counter(
    source: _WindowSource,
    caps: tuple[float, float],
    carried_spend: float,
    rollover: bool,
    frozen_reset_clock: datetime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reset_budget_job_module.litellm, "budget_rollover", rollover)
    client: Final = _window_prisma_client()
    assert source.counters is not None
    counter: Final = source.counters[1]("duplicate", "1h")
    counters: Final = FakeSpendCounters(redis={counter: 150.0}, memory={counter: 150.0})
    windows: Final = tuple(
        {"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": cap} for cap in caps
    )
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(source, "duplicate", windows, frozen_reset_clock, counters.store())

    assert counters.redis == counters.memory == {counter: carried_spend if rollover else 0.0}
    saved: Final = json.loads(_window_cas_writes(client)[0][3])
    assert datetime.fromisoformat(saved[0]["reset_at"]) > frozen_reset_clock
    assert saved == [
        {**window, "reset_at": saved[0]["reset_at"], "window_start": "2024-06-15T10:00:00+00:00"}
        for window in windows
    ]
    assert [roll[3] for roll in _window_spend_rolls(client)] == [("1h",)]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", _WINDOW_SOURCES[:3], ids=("user", "key", "team"))
@pytest.mark.parametrize("expired_first", (True, False), ids=("expired-first", "expired-last"))
async def test_duplicate_unexpired_window_does_not_reduce_the_shared_rollover(
    source: _WindowSource,
    expired_first: bool,
    frozen_reset_clock: datetime,
    rollover_enabled: None,
) -> None:
    client: Final = _window_prisma_client()
    assert source.counters is not None
    counter: Final = source.counters[1]("duplicate", "1h")
    counters: Final = FakeSpendCounters(redis={counter: 150.0}, memory={counter: 150.0})
    expired: Final = {"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": 100.0}
    upcoming: Final = {"budget_duration": "1h", "reset_at": "2024-06-15T12:00:00Z", "max_budget": 30.0}
    windows: Final = (expired, upcoming) if expired_first else (upcoming, expired)
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(source, "duplicate", windows, frozen_reset_clock, counters.store())

    assert counters.redis == counters.memory == {counter: 50.0}
    saved: Final = json.loads(_window_cas_writes(client)[0][3])
    expired_index: Final = 0 if expired_first else 1
    advanced: Final = {
        **expired, "reset_at": saved[expired_index]["reset_at"], "window_start": "2024-06-15T10:00:00+00:00"
    }
    assert datetime.fromisoformat(advanced["reset_at"]) > frozen_reset_clock
    assert saved == ([advanced, upcoming] if expired_first else [upcoming, advanced])
    assert [roll[3] for roll in _window_spend_rolls(client)] == [("1h",)]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", _WINDOW_SOURCES[:3], ids=("user", "key", "team"))
@pytest.mark.parametrize("reverse", (False, True), ids=("original-order", "reversed-order"))
async def test_duplicate_window_cas_retry_recalculates_from_fresh_limits_and_spend(
    source: _WindowSource,
    reverse: bool,
    frozen_reset_clock: datetime,
    rollover_enabled: None,
) -> None:
    client: Final = _window_prisma_client()
    assert source.counters is not None
    counter: Final = source.counters[1]("duplicate-race", "1h")
    counters: Final = FakeSpendCounters(redis={counter: 150.0}, memory={counter: 150.0})
    windows: Final = tuple(
        {"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": cap}
        for cap in ((30.0, 100.0) if reverse else (100.0, 30.0))
    )
    fresh: Final = tuple(
        {**window, "max_budget": cap}
        for window, cap in zip(windows, (40.0, 80.0) if reverse else (80.0, 40.0), strict=True)
    )

    async def reload_limits(query: str, *args: object) -> list[dict[str, str]]:
        assert counters.redis == counters.memory == {counter: 150.0}
        assert _window_spend_rolls(client) == []
        assert counters.redis is not None
        counters.redis[counter] = 200.0
        counters.memory[counter] = 200.0
        return [{"budget_limits": json.dumps(fresh)}]

    client.db.execute_raw.side_effect = (0, 1, 1)
    client.db.query_raw = AsyncMock(side_effect=reload_limits)
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(source, "duplicate-race", windows, frozen_reset_clock, counters.store())

    assert counters.redis == counters.memory == {counter: 80.0}
    original_write, retry = _window_cas_writes(client)
    assert json.loads(original_write[2]) == list(windows)
    assert json.loads(retry[2]) == list(fresh)
    saved: Final = json.loads(retry[3])
    assert datetime.fromisoformat(saved[0]["reset_at"]) > frozen_reset_clock
    assert saved == [
        {**window, "reset_at": saved[0]["reset_at"], "window_start": "2024-06-15T10:00:00+00:00"}
        for window in fresh
    ]
    assert [roll[3] for roll in _window_spend_rolls(client)] == [("1h",)]


@pytest.mark.asyncio
async def test_many_duplicate_windows_roll_once_per_duration_without_losing_config(
    frozen_reset_clock: datetime,
) -> None:
    client: Final = _window_prisma_client()
    source: Final = _WINDOW_SOURCES[1]
    windows: Final = (
        ({"budget_duration": "1d", "reset_at": "2024-06-15T00:00:00Z", "max_budget": 20.0},) * 5000
        + ({"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z", "max_budget": 10.0},) * 5000
    )
    counters: Final = FakeSpendCounters(redis={})
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(source, "large-key", windows, frozen_reset_clock, counters.store())

    assert client.db.execute_raw.await_count == 2
    assert _window_spend_rolls(client)[0][3] == ("1d", "1h")
    saved: Final = json.loads(_window_cas_writes(client)[0][3])
    assert len(saved) == 10000
    assert all(datetime.fromisoformat(window["reset_at"]) > frozen_reset_clock for window in saved)
    assert [window["max_budget"] for window in saved] == [20.0] * 5000 + [10.0] * 5000
    assert len([command for command in counters.commands if command.startswith("SET ")]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("source", tuple(source for source in _WINDOW_SOURCES if source.counters), ids=("user", "key", "team"))
@pytest.mark.parametrize("failure", ("invalid-json", "transaction"))
async def test_bad_window_row_does_not_stop_healthy_rows_in_this_page_or_the_next(
    source: _WindowSource,
    failure: str,
    frozen_reset_clock: datetime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: Final = _window_prisma_client()
    windows: Final = ({"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z"},)
    assert source.counters is not None
    bad, same_page, next_page = (source.counters[1](identity, "1h") for identity in ("a", "b", "c"))
    counters: Final = FakeSpendCounters(redis=None, memory={bad: 12.0, same_page: 12.0, next_page: 12.0})
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client.db.query_raw = AsyncMock(side_effect=(
        [
            {source.id_column: "a", "budget_limits": "{" if failure == "invalid-json" else windows},
            {source.id_column: "b", "budget_limits": windows},
        ],
        [{source.id_column: "c", "budget_limits": windows}],
    ))

    async def execute(query: str, *args: object) -> int:
        if args[0] == "a":
            raise RuntimeError("isolated transaction failure")
        return 1

    client.db.execute_raw.side_effect = execute
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_windows_for(source, frozen_reset_clock, counters.store())

    assert [call.args[1] for call in client.db.query_raw.await_args_list] == ["", "b"]
    assert counters.memory == {bad: 12.0, same_page: 0.0, next_page: 0.0}
    assert [roll[2] for roll in _window_spend_rolls(client)] == ["b", "c"]


def test_reset_budget_windows_skips_unexpired_key_window(monkeypatch):
    """If `reset_at` is in the future, no write should happen for that key."""
    now = datetime.utcnow()
    future = (now + timedelta(hours=1)).isoformat() + "Z"

    key_rows = [
        {
            "token": "sk-future",
            "budget_limits": [{"budget_duration": "1d", "reset_at": future}],
        }
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])

    asyncio.run(job.reset_budget_windows())

    assert _window_cas_writes(prisma_client) == ()


def test_reset_budget_windows_resets_expired_team_window(monkeypatch):
    """Same as the key test, but for teams."""
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=1)).isoformat() + "Z"

    team_rows = [
        {
            "team_id": "team-expired",
            "budget_limits": [{"budget_duration": "30d", "reset_at": expired}],
        }
    ]
    job, prisma_client, spend_counter_cache = _make_reset_budget_windows_job(
        monkeypatch, key_rows=[], team_rows=team_rows
    )

    asyncio.run(job.reset_budget_windows())

    ((query, row_id, expected, payload),) = _window_cas_writes(prisma_client)
    assert 'WHERE "team_id" = $1::text' in query
    assert row_id == "team-expired"
    assert json.loads(expected) == team_rows[0]["budget_limits"]
    assert json.loads(payload)[0]["reset_at"] != expired

    assert spend_counter_cache.memory["spend:team:team-expired:window:30d"] == 0.0


def test_reset_budget_windows_handles_string_budget_limits(monkeypatch):
    """Defensive: if `query_raw` returns `budget_limits` as a JSON-encoded
    string (driver-dependent), the code still parses and resets it.
    """
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=1)).isoformat() + "Z"

    key_rows = [
        {
            "token": "sk-string-limits",
            "budget_limits": json.dumps([{"budget_duration": "1d", "reset_at": expired}]),
        }
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])

    asyncio.run(job.reset_budget_windows())

    ((_, row_id, expected, payload),) = _window_cas_writes(prisma_client)
    assert row_id == "sk-string-limits"
    assert json.loads(expected) == json.loads(key_rows[0]["budget_limits"])
    assert json.loads(payload)[0]["reset_at"] != expired


def test_reset_budget_windows_skips_row_with_empty_budget_limits(monkeypatch):
    """A row whose `budget_limits` comes back as an empty/falsy payload
    (shouldn't happen given the WHERE filter, but we guard anyway) must not
    trigger an update or crash the loop."""
    key_rows = [
        {"token": "sk-empty-list", "budget_limits": []},
        {"token": "sk-empty-str", "budget_limits": ""},
    ]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])

    asyncio.run(job.reset_budget_windows())

    assert _window_cas_writes(prisma_client) == ()


def test_reset_budget_windows_query_error_does_not_break_team_path(monkeypatch):
    """If the key query raises, the teams path still runs (and vice-versa).
    Each side has its own try/except; this locks that in."""
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=1)).isoformat() + "Z"

    prisma_client = _window_prisma_client()

    async def fake_query_raw(query: str, *args, **kwargs):
        if '"LiteLLM_VerificationToken"' in query:
            raise RuntimeError("boom")
        if '"LiteLLM_TeamTable"' in query:
            return [
                {
                    "team_id": "team-ok",
                    "budget_limits": [{"budget_duration": "1d", "reset_at": expired}],
                }
            ]
        raise AssertionError(query)

    prisma_client.db.query_raw = AsyncMock(side_effect=fake_query_raw)

    fake_module = types.ModuleType("litellm.proxy.proxy_server")
    fake_module.spend_counter_store = FakeSpendCounters(redis=None).store()
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", fake_module)

    job = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=prisma_client)

    asyncio.run(job.reset_budget_windows())  # must not raise

    assert len(_window_cas_writes(prisma_client)) == 1


# ---------------------------------------------------------------------------
# Counter invalidation on budget reset
# ---------------------------------------------------------------------------


def _make_counter_invalidation_job(monkeypatch):
    """Stub spend_counter_store (and user_api_key_cache) so we can observe
    invalidation calls.

    Both caches are looked up via ``from litellm.proxy.proxy_server import
    <name>`` inside the reset job, so we publish them on a fake module.
    """
    spend_counter_cache = FakeSpendCounters()

    user_api_key_cache = MagicMock()
    user_api_key_cache.async_delete_cache = AsyncMock()

    # Batch deletes fan out to the same per-key calls the real DualCache makes,
    # so an assertion reads "this key was invalidated" whether the caller went
    # one key at a time or a page at a time.
    async def _delete_management_keys(keys):
        for key in keys:
            await user_api_key_cache.async_delete_cache(key=key)

    user_api_key_cache.async_delete_cache_keys = AsyncMock(side_effect=_delete_management_keys)

    fake_module = types.ModuleType("litellm.proxy.proxy_server")
    fake_module.spend_counter_store = spend_counter_cache.store()
    fake_module.user_api_key_cache = user_api_key_cache
    fake_module.redis_usage_cache = None
    fake_module.proxy_config = types.SimpleNamespace(cache_invalidation=None)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", fake_module)

    spend_counter_cache.user_api_key_cache = user_api_key_cache  # pyright: ignore[reportAttributeAccessIssue]  # the test reads both caches off one handle
    return spend_counter_cache


def test_reset_budget_for_keys_invalidates_redis_counter(reset_budget_job, mock_prisma_client, monkeypatch):
    """Key budget reset must clear the Redis spend counter."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)

    now = datetime.now(timezone.utc)
    mock_prisma_client.data["key"] = [
        type(
            "Key",
            (),
            {
                "spend": 100.0,
                "budget_duration": "30d",
                "budget_reset_at": now,
                "id": "key-1",
                "token": "sk-abc",
            },
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    assert {"spend:key:sk-abc", "spend:committed:key:sk-abc"} <= counter_cache.deleted()


def _expired_key_row() -> object:
    return type(
        "Key",
        (),
        {
            "spend": 100.0,
            "budget_duration": "30d",
            "budget_reset_at": datetime.now(timezone.utc),
            "id": "key-1",
            "token": "sk-abc",
        },
    )


def test_reset_budget_for_keys_without_redis_clears_the_counter_and_its_committed_twin(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    counter_cache.redis = None
    counter_cache.memory.update({"spend:key:sk-abc": 100.0, "spend:committed:key:sk-abc": 100.0})
    mock_prisma_client.data["key"] = [_expired_key_row()]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    assert counter_cache.memory == {}


def test_a_redis_failure_on_the_key_reset_still_drops_its_committed_twin_locally(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    counter_cache.failing = frozenset({"delete"})
    counter_cache.memory.update({"spend:key:sk-abc": 100.0, "spend:committed:key:sk-abc": 100.0})
    mock_prisma_client.data["key"] = [_expired_key_row()]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    assert counter_cache.memory == {}


def test_reset_budget_for_users_invalidates_redis_counter(reset_budget_job, mock_prisma_client, monkeypatch):
    """User budget reset must clear the Redis spend counter."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)

    now = datetime.now(timezone.utc)
    mock_prisma_client.data["user"] = [
        type(
            "User",
            (),
            {
                "spend": 50.0,
                "budget_duration": "7d",
                "budget_reset_at": now,
                "id": "user-1",
                "user_id": "alice",
            },
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_users())

    assert "spend:user:alice" in counter_cache.deleted()


def test_reset_budget_for_proxy_budget_row_invalidates_global_spend_cache(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """Regression for LIT-4309: resetting the proxy-wide budget aggregate row
    ("litellm-proxy-budget") must also drop the cached global-spend
    accumulator ("{admin}:spend") that _global_proxy_budget_check enforces
    against. Without the invalidation, the cached value survives the DB reset
    and the global cap keeps blocking requests for the whole next window."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)

    now = datetime.now(timezone.utc)
    mock_prisma_client.data["user"] = [
        type(
            "User",
            (),
            {
                "spend": 150.0,
                "budget_duration": "30d",
                "budget_reset_at": now,
                "id": "row-1",
                "user_id": "litellm-proxy-budget",
            },
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_users())

    counter_cache.user_api_key_cache.async_delete_cache.assert_any_call(key="default_user_id:spend")


def test_reset_budget_for_ordinary_user_does_not_touch_global_spend_cache(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """The global-spend accumulator must only be dropped when the proxy
    budget aggregate row itself resets, not on every user reset."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)

    now = datetime.now(timezone.utc)
    mock_prisma_client.data["user"] = [
        type(
            "User",
            (),
            {
                "spend": 50.0,
                "budget_duration": "7d",
                "budget_reset_at": now,
                "id": "user-1",
                "user_id": "alice",
            },
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_users())

    assert not any(
        call.kwargs.get("key") == "default_user_id:spend"
        for call in counter_cache.user_api_key_cache.async_delete_cache.call_args_list
    )


def test_reset_budget_for_teams_invalidates_redis_counter(reset_budget_job, mock_prisma_client, monkeypatch):
    """Team budget reset must clear the Redis spend counter."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)

    now = datetime.now(timezone.utc)
    mock_prisma_client.data["team"] = [
        type(
            "Team",
            (),
            {
                "spend": 200.0,
                "budget_duration": "1mo",
                "budget_reset_at": now,
                "id": "team-1",
                "team_id": "team-x",
            },
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_teams())

    assert "spend:team:team-x" in counter_cache.deleted()


def test_reset_does_not_zero_counter_when_db_write_fails(monkeypatch):
    """
    Regression for #27730 (the bypass-half).

    If the DB write inside the reset job raises (e.g. Prisma DataError on a
    row carrying object_permission_id or budget_limits), the Redis spend
    counter MUST NOT be zeroed — that would let get_current_spend admit
    requests past the cap while the DB row still holds the over-budget
    spend.

    Pre-fix: _reset_budget_common pre-zeroed the counter before the DB
    write attempt, opening the bypass window.
    Post-fix: counter invalidation lives in the caller, AFTER the DB write
    commits. If the write raises, the post-write invalidation never runs.
    """
    counter_cache = _make_counter_invalidation_job(monkeypatch)

    now = datetime.now(timezone.utc)
    prisma_client = MagicMock()

    matching_key = type(
        "Key",
        (),
        {
            "spend": 100.0,
            "budget_duration": "30d",
            "budget_reset_at": now - timedelta(seconds=1),
            "token": "sk-failing",
        },
    )

    # get_data returns one key needing reset; the batched DB write then explodes.
    async def fake_get_data(table_name, query_type, **kwargs):
        if table_name == "key":
            return [matching_key]
        return []

    prisma_client.get_data = fake_get_data

    batcher = MagicMock()
    batcher.litellm_verificationtoken.update = MagicMock()

    async def failing_commit():
        raise RuntimeError("simulated Prisma DataError on update")

    batcher.commit = failing_commit
    prisma_client.db.batch_ = MagicMock(return_value=batcher)

    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=prisma_client)

    asyncio.run(job.reset_budget_for_litellm_keys())

    # CRITICAL: counter invalidation must NOT have been called at all —
    # the DB write raised before the post-write invalidation loop. Using
    # assert_not_called() instead of iterating call_args_list, because the
    # latter is vacuously true when the list is empty (would pass even if
    # the bypass were re-introduced via a different code path).
    assert counter_cache.deleted() == frozenset()


def test_reset_budget_for_keys_writes_only_spend_and_reset_at(reset_budget_job, mock_prisma_client):
    """
    Regression for #27730 (the trigger-half).

    The reset job must write only {spend, budget_reset_at} per row — never
    the full key object. Sending the full object via the old update_data
    batcher path made Prisma reject any row carrying object_permission_id
    or budget_limits (both became non-NULL on UI-created keys after v1.84.0).
    """
    now = datetime.now(timezone.utc)
    key_with_problematic_fields = type(
        "LiteLLM_VerificationToken",
        (),
        {
            "spend": 50.0,
            "budget_duration": "30d",
            "budget_reset_at": now,
            "token": "sk-problematic",
            "object_permission_id": "perm-abc",  # would be rejected on update
            "budget_limits": [{"max_budget": 5}],  # would be rejected on update
            "metadata": {"some": "thing"},
        },
    )
    mock_prisma_client.data["key"] = [key_with_problematic_fields]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    key_writes = [c for c in mock_prisma_client.db.batch_calls if c["table"] == "key"]
    assert len(key_writes) == 1
    payload_keys = set(key_writes[0]["data"].keys())
    assert payload_keys == {"spend", "budget_reset_at"}, (
        f"reset payload must not include any field besides spend / budget_reset_at, "
        f"got: {payload_keys}. Any extra field (object_permission_id, budget_limits, etc.) "
        f"trips Prisma DataError and detonates the whole batch."
    )


_INVALIDATION_CASES = [
    (
        "litellm_teammembership",
        {"user_id": "alice", "team_id": "team-x", "budget_id": "budget-1"},
        "spend:team_member:alice:team-x",
        {"team-x_alice"},
        False,
    ),
    ("litellm_verificationtoken", {"token": "sk-linked"}, "spend:key:sk-linked", {"sk-linked"}, True),
    (
        "litellm_organizationtable",
        {"organization_id": "org-acme"},
        "spend:org:org-acme",
        {"org_id:org-acme", "org_id:org-acme:with_budget"},
        False,
    ),
    ("litellm_tagtable", {"tag_name": "tenant-42"}, "spend:tag:tenant-42", {"tag:tenant-42"}, True),
    (
        "litellm_modelaccessgroupbudgettable",
        {"access_group_name": "gpt-4-group"},
        "spend:model_access_group:gpt-4-group",
        {"model_access_group:gpt-4-group"},
        False,
    ),
    ("litellm_projecttable", {"project_id": "proj-1"}, "spend:project:proj-1", {"project_id:proj-1"}, False),
]


@pytest.mark.parametrize("spend", [3.0, 0.0], ids=["spent", "nothing_to_zero"])
@pytest.mark.parametrize(
    "table_attr, columns, counter_key, cache_keys, cached_with_local_spend",
    _INVALIDATION_CASES,
    ids=["team_membership", "key", "org", "tag", "model_access_group", "project"],
)
def test_budget_table_reset_invalidates_counters_and_management_cache(
    reset_budget_job,
    mock_prisma_client,
    monkeypatch,
    table_attr,
    columns,
    counter_key,
    cache_keys,
    cached_with_local_spend,
    spend,
):
    """Every row the cascade zeroes gets its spend counter cleared and its
    management-cache entry dropped.

    Both matter. ``SpendCounterReseed.from_db`` returns None for tags, so once
    the counter expires the budget check falls back to the cached row's
    ``.spend``; and for keys, orgs and team memberships another pod's cached
    object can stay pinned above the zeroed DB row until its TTL. Team
    membership cache keys follow auth's ``{team_id}_{user_id}`` shape, and orgs
    carry both the plain and the ``:with_budget`` entry.

    A row with nothing to zero still loses its counter, which can hold charges
    undelivered at the reset. Keys and tags lose their cached row too, because
    ``update_cache`` adds local spend to it that the DB row never held.
    """
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    getattr(mock_prisma_client.db, table_attr).set_find_many_results([type("Row", (), {**columns, "spend": spend})])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert counter_key in counter_cache.deleted()
    deleted = {call.kwargs.get("key") for call in counter_cache.user_api_key_cache.async_delete_cache.await_args_list}
    assert (cache_keys if spend > 0 or cached_with_local_spend else set()) <= deleted


def test_budget_table_reset_invalidates_every_tag_not_just_the_first(reset_budget_job, mock_prisma_client, monkeypatch):
    """When several tags share the expiring tier, all of them are evicted."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    mock_prisma_client.db.litellm_tagtable.set_find_many_results(
        [type("Tag", (), {"tag_name": name}) for name in ("tenant-a", "tenant-b", "tenant-c")]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    deleted = {call.kwargs.get("key") for call in counter_cache.user_api_key_cache.async_delete_cache.await_args_list}
    assert deleted == {"tag:tenant-a", "tag:tenant-b", "tag:tenant-c"}


def test_budget_table_reset_invalidates_enduser_counter_and_cache(reset_budget_job, mock_prisma_client, monkeypatch):
    """When an end user's budget resets, its Redis spend counter is zeroed and its management cache is evicted."""
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    budget: Final = _budget_row(budget_id="budget-1")
    mock_prisma_client.data["budget"] = [budget]
    test_enduser: Final = type(
        "LiteLLM_EndUserTable",
        (),
        {
            "spend": 20.0,
            "litellm_budget_table": budget,
            "budget_id": "budget-1",
            "user_id": "customer-42",
        },
    )
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([test_enduser])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert "spend:end_user:customer-42" in counter_cache.deleted()
    deleted: Final = {
        call.kwargs.get("key") for call in counter_cache.user_api_key_cache.async_delete_cache.await_args_list
    }
    assert "end_user_id:customer-42" in deleted


def test_enduser_invalidation_is_paged_and_batched(reset_budget_job, mock_prisma_client, monkeypatch):
    """The post-commit invalidation walk stays bounded in memory and in round trips.

    Reading every customer on an expiring tier into one result set puts a
    customer-count-sized list in the proxy's heap on every tick, which is an OOM
    on a large enough deployment rather than a slow tick. Awaiting one cache call
    per customer makes the last customer wait out every customer ahead of it.
    Both regress silently, so pin the page size, the strictly advancing cursor,
    and one batched call per page. The paged reset ahead of the commit
    invalidates its pages too, so the cache calls count both walks.
    """
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    population: Final = RESET_BUDGET_JOB_BATCH_SIZE * 2 + 3
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [
            type("EndUser", (), {"user_id": f"cust-{i:06d}", "spend": 5.0, "budget_id": "budget-1"})
            for i in range(population)
        ]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    reads: Final = mock_prisma_client.db.litellm_endusertable.find_many_calls
    assert [read["take"] for read in reads] == [RESET_BUDGET_JOB_BATCH_SIZE] * 6
    assert [read["where"]["user_id"]["gt"] for read in reads] == [
        "",
        f"cust-{RESET_BUDGET_JOB_BATCH_SIZE - 1:06d}",
        f"cust-{RESET_BUDGET_JOB_BATCH_SIZE * 2 - 1:06d}",
    ] * 2

    assert len(counter_cache.deletes) == 6
    assert counter_cache.user_api_key_cache.async_delete_cache_keys.await_count == 6

    invalidated: Final = counter_cache.deleted()
    assert invalidated == {f"spend:end_user:cust-{i:06d}" for i in range(population)} | {
        f"spend:committed:end_user:cust-{i:06d}" for i in range(population)
    }
    evicted: Final = {
        key for call in counter_cache.user_api_key_cache.async_delete_cache_keys.await_args_list for key in call.args[0]
    }
    assert evicted == {f"end_user_id:cust-{i:06d}" for i in range(population)}


def _tier_member(index: int):
    """A member of budget-1 with nothing spent, every user in two teams so a page can end between a user's teams."""
    return type(
        "Membership",
        (),
        {
            "user_id": f"user-{(index + 1) // 2:06d}",
            "team_id": f"team-{(index + 1) % 2}",
            "budget_id": "budget-1",
            "spend": 0.0,
        },
    )


def test_linked_invalidation_pages_each_table_by_its_whole_key_and_drops_rows_with_no_spend(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """The reset starts the period of every row on the tier, spent or not, so every row's counter drops. The rows of
    one tier are unbounded, so they are read a page at a time, and a page can end between two teams of one user:
    a cursor on the user alone would skip that user's next team and leave its counter holding the closed period."""
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    population: Final = RESET_BUDGET_JOB_BATCH_SIZE * 2 + 3
    members: Final = [_tier_member(i) for i in range(population)]
    mock_prisma_client.db.litellm_teammembership.set_find_many_results(members)

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    reads: Final = [
        read
        for read in mock_prisma_client.db.linked_page_reads
        if read["table"] == "LiteLLM_TeamMembership" and not read["spent_only"]
    ]
    assert [(read["cursor"], read["limit"]) for read in reads] == [
        (cursor, RESET_BUDGET_JOB_BATCH_SIZE)
        for cursor in (
            ("", ""),
            (members[RESET_BUDGET_JOB_BATCH_SIZE - 1].user_id, members[RESET_BUDGET_JOB_BATCH_SIZE - 1].team_id),
            (members[RESET_BUDGET_JOB_BATCH_SIZE * 2 - 1].user_id, members[RESET_BUDGET_JOB_BATCH_SIZE * 2 - 1].team_id),
        )
    ]
    assert {key for key in counter_cache.deleted() if key.startswith("spend:team_member:")} == {
        f"spend:team_member:{member.user_id}:{member.team_id}" for member in members
    }


def test_a_failed_linked_page_read_still_drops_the_counters_of_the_other_tables(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """The reset has committed by the time the counters drop, so a table whose read fails keeps its counters until
    they expire, and the tables after it still drop theirs."""
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    orgs: Final = mock_prisma_client.db.litellm_organizationtable
    orgs.set_find_many_results([type("Org", (), {"organization_id": "org-1", "budget_id": "budget-1", "spend": 0.0})])
    orgs.set_find_many_error(0, RuntimeError("connection reset while paging orgs"))
    mock_prisma_client.db.litellm_tagtable.set_find_many_results(
        [type("Tag", (), {"tag_name": "tag-1", "budget_id": "budget-1", "spend": 0.0})]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.batchers[0].committed is True
    assert "spend:tag:tag-1" in counter_cache.deleted()
    assert "spend:org:org-1" not in counter_cache.deleted()


def test_enduser_invalidation_reports_a_page_read_failure_instead_of_a_clean_finish(mock_prisma_client, monkeypatch):
    """A page that fails to read is not the end of the customer list.

    The tier's window is already advanced by the time this walk runs, so no later
    tick comes back for the customers past the page that failed: their cached
    spend goes on rejecting requests until it expires. Returning the same empty
    page normal end-of-data returns hid that behind a report of a clean pass.
    """
    _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    endusers: Final = mock_prisma_client.db.litellm_endusertable
    endusers.set_find_many_results(
        [
            type("EndUser", (), {"user_id": f"cust-{i:06d}", "spend": 5.0, "budget_id": "budget-1"})
            for i in range(RESET_BUDGET_JOB_BATCH_SIZE + 3)
        ]
    )
    endusers.set_find_many_error(3, RuntimeError("connection reset while paging customers"))
    logging_obj: Final = RecordingProxyLogging()
    job: Final = ResetBudgetJob(proxy_logging_obj=logging_obj, prisma_client=mock_prisma_client)

    _run_and_drain_hooks(job.reset_budget_for_litellm_budget_table)

    metadata: Final = logging_obj.service_logging_obj.success_calls[0]["event_metadata"]
    assert metadata["enduser_invalidation_truncated"] is True
    assert metadata["num_endusers_updated"] == RESET_BUDGET_JOB_BATCH_SIZE


def test_a_failed_counter_batch_still_evicts_the_management_cache(reset_budget_job, mock_prisma_client, monkeypatch):
    """The spend counters and the management cache are invalidated independently.

    Sharing one handler meant a Redis failure on the counters returned before the
    management cache was touched at all. The commit has already zeroed those rows
    by then, so the cached objects keep authorizing against their pre-reset spend
    until they expire.
    """
    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    counter_cache.fail = True
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [type("EndUser", (), {"user_id": "customer-42", "spend": 5.0, "budget_id": "budget-1"})]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    evicted: Final = {
        key for call in counter_cache.user_api_key_cache.async_delete_cache_keys.await_args_list for key in call.args[0]
    }
    assert "end_user_id:customer-42" in evicted


def test_budget_table_reset_commits_even_when_cache_eviction_fails(reset_budget_job, mock_prisma_client, monkeypatch):
    """Eviction runs after the commit, so a broken cache cannot undo the write."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    counter_cache.user_api_key_cache.async_delete_cache = AsyncMock(side_effect=RuntimeError("cache unavailable"))
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    mock_prisma_client.db.litellm_tagtable.set_find_many_results([type("Tag", (), {"tag_name": "tenant-42"})])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert [write["where"]["spend"] for write in _batch_writes(mock_prisma_client, "tag", op="update_many")] == [
        {"lte": 0},
        {"gt": 0},
    ]
    assert mock_prisma_client.db.batchers[0].committed is True


# ---------------------------------------------------------------------------
# Model access group budgets ride the same cascade
# ---------------------------------------------------------------------------


def _model_access_group_row(name: str = "gpt-4-group", spend: float = 12.0, budget_id: str = "budget-1"):
    """A LiteLLM_ModelAccessGroupBudgetTable row, shaped like prisma hands it back."""
    return type("AccessGroup", (), {"access_group_name": name, "spend": spend, "budget_id": budget_id})


def test_access_group_reset_only_matches_rows_that_have_spend(reset_budget_job, mock_prisma_client, monkeypatch):
    """The zeroing write is filtered to spend > 0 on the due tiers, and a group sitting at spend 0 only gets its
    period start. A group hanging off a tier that is not due yet must not be swept along, so the write and the
    cache walk both name only the due tiers.
    """
    _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-due", budget_duration="7d")]
    mock_prisma_client.db.litellm_modelaccessgroupbudgettable.set_find_many_results(
        [_model_access_group_row(budget_id="budget-due")]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    expected_where = {"budget_id": {"in": ["budget-due"]}, "spend": {"gt": 0}}
    assert {
        tuple(read["budget_ids"])
        for read in mock_prisma_client.db.linked_page_reads
        if read["table"] == "LiteLLM_ModelAccessGroupBudgetTable"
    } == {("budget-due",)}
    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    assert _batch_writes(mock_prisma_client, "model_access_group", op="update_many") == [
        _period_start_write("model_access_group", {"budget_id": {"in": ["budget-due"]}}, closed_at),
        {
            "table": "model_access_group",
            "op": "update_many",
            "where": expected_where,
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]


def test_access_groups_are_untouched_when_no_budget_is_due(reset_budget_job, mock_prisma_client, monkeypatch):
    """No due tier means the group table is never read, written or evicted."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.db.litellm_modelaccessgroupbudgettable.set_find_many_results([_model_access_group_row()])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert mock_prisma_client.db.linked_page_reads == []
    assert _batch_writes(mock_prisma_client, "model_access_group") == []
    assert counter_cache.deleted() == frozenset()
    counter_cache.user_api_key_cache.async_delete_cache.assert_not_awaited()


def test_budget_table_reset_invalidates_every_access_group_not_just_the_first(
    reset_budget_job, mock_prisma_client, monkeypatch
):
    """When several groups share the expiring tier, all of them are evicted."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-1")]
    mock_prisma_client.db.litellm_modelaccessgroupbudgettable.set_find_many_results(
        [_model_access_group_row(name=name) for name in ("group-a", "group-b", "group-c")]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    deleted = {call.kwargs.get("key") for call in counter_cache.user_api_key_cache.async_delete_cache.await_args_list}
    assert deleted == {"model_access_group:group-a", "model_access_group:group-b", "model_access_group:group-c"}
    for name in ("group-a", "group-b", "group-c"):
        assert f"spend:model_access_group:{name}" in counter_cache.deleted()


def test_project_reset_zeroes_spend_on_due_tiers(reset_budget_job, mock_prisma_client, monkeypatch):
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-due", budget_duration="7d")]
    mock_prisma_client.db.litellm_projecttable.set_find_many_results(
        [type("Project", (), {"project_id": "proj-1", "spend": 12.0, "budget_id": "budget-due"})]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    expected_where = {"budget_id": {"in": ["budget-due"]}, "spend": {"gt": 0}}
    assert "spend:project:proj-1" in counter_cache.deleted()
    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    assert _batch_writes(mock_prisma_client, "project", op="update_many") == [
        _period_start_write("project", {"budget_id": {"in": ["budget-due"]}}, closed_at),
        {
            "table": "project",
            "op": "update_many",
            "where": expected_where,
            "data": {"spend": 0, "budget_period_start": closed_at},
        },
    ]
    assert mock_prisma_client.db.batchers[0].committed is True


def test_budget_cascade_carries_access_group_overage_when_rollover_enabled(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    """A group 5 over the tier cap keeps a spend of 5 in the next window, the
    same way a tag or a team member does: over-cap rows are decremented by the
    cap, the rest are zeroed, and the counter is seeded with the carried spend."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    mock_prisma_client.data["budget"] = [_budget_row(budget_id="budget-roll", budget_duration="7d", max_budget=10.0)]
    mock_prisma_client.db.litellm_modelaccessgroupbudgettable.set_find_many_results(
        [_model_access_group_row(spend=15.0, budget_id="budget-roll")]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    writes = _batch_writes(mock_prisma_client, "model_access_group")
    closed_at: Final = mock_prisma_client.data["budget"][0].budget_reset_at
    assert {
        "table": "model_access_group",
        "op": "update_many",
        "where": {"budget_id": "budget-roll", "spend": {"gt": 10.0}},
        "data": {"spend": {"decrement": 10.0}, "budget_period_start": closed_at},
    } in writes
    assert {
        "table": "model_access_group",
        "op": "update_many",
        "where": {"budget_id": "budget-roll", "spend": {"gt": 0, "lte": 10.0}},
        "data": {"spend": 0, "budget_period_start": closed_at},
    } in writes
    assert _replay_spend_writes(writes, 15.0) == 5.0
    assert _replay_spend_writes(writes, 8.0) == 0
    assert "spend:model_access_group:gpt-4-group" in counter_cache.deleted()


# ---------------------------------------------------------------------------
# Atomicity of the budget-table cascade (LIT-5138)
# ---------------------------------------------------------------------------


class FailingCommitDB(MockDB):
    """Batches that blow up at commit, like a Postgres timeout mid-cascade."""

    def batch_(self):
        batcher = super().batch_()

        async def _fail():
            raise RuntimeError("simulated Postgres timeout mid-cascade")

        batcher.commit = _fail
        return batcher


class FailingTeamMembershipDB(MockDB):
    """Queueing the team-membership reset raises, i.e. the cascade breaks after
    earlier writes are already queued."""

    def batch_(self):
        batcher = super().batch_()

        def _fail(where, data):
            raise RuntimeError("simulated failure queueing the team-membership reset")

        batcher.litellm_teammembership.update_many = _fail
        return batcher


class OrderRecordingDB(MockDB):
    """Appends a marker to a shared list when a batch commits."""

    def __init__(self, events):
        super().__init__()
        self._events = events

    def batch_(self):
        batcher = super().batch_()
        wrapped = batcher.commit

        async def _record_commit():
            self._events.append("commit")
            return await wrapped()

        batcher.commit = _record_commit
        return batcher


def _job_with_expired_budget(db, proxy_logging=None):
    """A job with one due tier and a linked tag, so cache invalidation has
    something to invalidate and its absence is a real signal."""
    prisma_client = MockPrismaClient()
    prisma_client.db = db
    prisma_client.data["budget"] = [_budget_row(budget_id="budget-1", budget_duration="7d")]
    db.litellm_tagtable.set_find_many_results([type("Tag", (), {"tag_name": "tenant-42"})])
    job = ResetBudgetJob(
        proxy_logging_obj=proxy_logging or MockProxyLogging(),
        prisma_client=prisma_client,
    )
    return job, prisma_client


@pytest.mark.parametrize(
    "db_factory",
    [FailingCommitDB, FailingTeamMembershipDB],
    ids=["commit-fails", "queueing-fails"],
)
def test_budget_reset_at_is_not_advanced_when_the_cascade_fails(db_factory, monkeypatch):
    """Regression for LIT-5138.

    The old code committed the new budget_reset_at first and zeroed the
    dependent spend afterwards. A failure part-way through left the tier
    stamped for the next window, so every later tick skipped it and team
    member / enduser / org / tag spend stayed at the cap for the whole window.
    One transaction means a failure anywhere persists nothing and the tier is
    still due on the next tick.
    """
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    job, prisma_client = _job_with_expired_budget(db_factory())

    asyncio.run(job.reset_budget_for_litellm_budget_table())  # swallowed, retried next tick

    assert prisma_client.db.batch_calls == [], "a failed cascade must not persist any write"
    assert prisma_client.db.batchers[0].committed is False
    assert prisma_client.updated_data["budget"] == [], "budget_reset_at must not be advanced outside the transaction"
    assert counter_cache.deleted() == frozenset()
    counter_cache.user_api_key_cache.async_delete_cache.assert_not_awaited()


def test_budget_cascade_writes_land_in_a_single_transaction(reset_budget_job, mock_prisma_client, monkeypatch):
    """Dependent spend and the budget_reset_at advance ride one batch, after
    the end-user pages have committed on their own."""
    _make_counter_invalidation_job(monkeypatch)
    now = datetime.now(timezone.utc)
    budget = _budget_row(budget_id="budget-1", budget_duration="7d")
    mock_prisma_client.data["budget"] = [budget]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [type("EndUser", (), {"spend": 5.0, "user_id": "enduser-1", "budget_id": "budget-1"})]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert len(mock_prisma_client.db.batchers) == 2, "one end-user page, then the cascade"
    enduser_page, batcher = mock_prisma_client.db.batchers
    assert enduser_page.committed is True
    assert {(call["table"], call["op"]) for call in enduser_page.calls} == {("enduser", "update_many")}
    assert batcher.committed is True
    assert {(call["table"], call["op"]) for call in batcher.calls} == {
        ("raw", "execute_raw"),
        ("team_membership", "update_many"),
        ("key", "update_many"),
        ("org", "update_many"),
        ("tag", "update_many"),
        ("model_access_group", "update_many"),
        ("project", "update_many"),
        ("customer_org", "update_many"),
        ("budget", "update_many"),
    }
    budget_write = next(call for call in batcher.calls if call["table"] == "budget")
    assert budget_write["data"]["budget_reset_at"] > now


def test_caches_are_invalidated_only_after_the_transaction_commits(monkeypatch):
    """A counter zeroed before the write lands would admit requests past the
    cap while the DB still holds the over-budget spend."""
    events = []
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    counter_cache.on_delete = lambda _: events.append("counter")

    job, _ = _job_with_expired_budget(OrderRecordingDB(events))

    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert events == ["commit", "counter"]


def test_failed_cascade_is_logged_as_a_cascade_failure(monkeypatch):
    """The failure log has to name what actually broke. The old catch-all
    blamed end users even when the team-membership write was the failure."""
    from unittest.mock import patch

    _make_counter_invalidation_job(monkeypatch)
    job, _ = _job_with_expired_budget(FailingTeamMembershipDB())

    with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_exception:
        asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert mock_exception.call_count == 1
    message = mock_exception.call_args.args[0]
    assert "cascade" in message
    for mentioned in ("team member", "enduser", "org", "tag", "model access group", "budget_reset_at"):
        assert mentioned in message, f"failure log should mention {mentioned}: {message}"


def _extract_reset_where(find_many_mock):
    """Return the ``where`` dict passed to a mocked repository ``find_many``."""
    assert find_many_mock.await_count == 1
    _, kwargs = find_many_mock.await_args
    return kwargs["where"]


def _asserts_null_reset_is_due(where):
    """A budget-reset ``find_many`` filter must select rows whose
    ``budget_reset_at`` is NULL but which have a ``budget_duration`` set, in
    addition to rows whose ``budget_reset_at`` is already in the past.

    Regression guard: a user/team seeded from ``default_internal_user_params``
    (or created via ``/user/new`` without an explicit ``budget_reset_at``) has
    ``budget_duration`` set but ``budget_reset_at = NULL``. A plain
    ``{"budget_reset_at": {"lt": now}}`` filter never matches NULL, so such rows
    would never be reset and their spend would accumulate for the lifetime of
    the row, silently exceeding ``max_budget``.
    """
    branches = where.get("OR")
    assert isinstance(branches, list), f"expected an OR filter, got {where!r}"

    has_null_branch = {"budget_reset_at": None} in branches
    has_expired_branch = any(isinstance(b, dict) and isinstance(b.get("budget_reset_at"), dict) for b in branches)
    assert has_null_branch, f"missing NULL-reset_at branch in {where!r}"
    assert has_expired_branch, f"missing expired-reset_at branch in {where!r}"
    assert where.get("NOT") == {"budget_duration": None}, f"NULL reset_at is only due with a duration: {where!r}"


_RESET_TABLE_ATTRS = {
    "user": "litellm_usertable",
    "team": "litellm_teamtable",
    "budget": "litellm_budgettable",
    "key": "litellm_verificationtoken",
}


def _run_reset_query(table_name, **extra):
    """Run ``get_data`` for one table's budget-reset query against a mocked
    prisma handle, and hand back the ``find_many`` mock it drove."""
    from litellm.proxy.utils import PrismaClient

    client = PrismaClient.__new__(PrismaClient)
    client.db = MagicMock()
    find_many = AsyncMock(return_value=[])
    setattr(getattr(client.db, _RESET_TABLE_ATTRS[table_name]), "find_many", find_many)

    now = datetime.now(timezone.utc)
    expires = {"expires": now} if table_name == "key" else {}
    asyncio.run(client.get_data(table_name=table_name, query_type="find_all", reset_at=now, **expires, **extra))
    return find_many


@pytest.mark.parametrize("table_name", ["user", "team", "budget", "key"])
def test_get_data_reset_query_applies_the_row_limit(table_name):
    """The reset job pages through due rows, so ``limit`` has to reach prisma as
    ``take``. Dropped, every worker goes back to pulling the entire expired set
    in one unbounded query at the same calendar boundary."""
    find_many = _run_reset_query(table_name, limit=7)

    assert find_many.await_args.kwargs["take"] == 7


@pytest.mark.parametrize("table_name", ["user", "team", "budget", "key"])
def test_get_data_reset_query_skips_rows_with_no_budget_duration(table_name):
    """A row with a past budget_reset_at but no budget_duration has no next
    window to move to, so it stays due forever. Fetching it means re-reading and
    re-zeroing it on every tick, and a full chunk of such rows makes the paged
    scan report no progress and starve the whole phase.
    """
    find_many = _run_reset_query(table_name)

    assert find_many.await_args.kwargs["where"]["NOT"] == {"budget_duration": None}


@pytest.mark.parametrize("table_name", ["user", "team", "budget", "key"])
def test_get_data_reset_query_is_unlimited_when_no_limit_is_passed(table_name):
    """Callers that pass no limit keep the old unbounded behaviour."""
    find_many = _run_reset_query(table_name)

    assert find_many.await_args.kwargs.get("take") is None


@pytest.mark.parametrize("table_name", ["user", "team"])
def test_get_data_reset_query_selects_null_budget_reset_at(table_name):
    """``PrismaClient.get_data(..., reset_at=...)`` for the user and team tables
    must select rows with a NULL ``budget_reset_at`` (and a non-NULL
    ``budget_duration``), matching the budget-table query. Without this, users
    auto-created from ``default_internal_user_params`` are never reset."""
    from litellm.proxy.utils import PrismaClient

    # Build a PrismaClient without running its heavy __init__; only .db is used.
    client = PrismaClient.__new__(PrismaClient)
    client.db = MagicMock()

    find_many = AsyncMock(return_value=[])
    table_attr = {
        "user": "litellm_usertable",
        "team": "litellm_teamtable",
    }[table_name]
    setattr(getattr(client.db, table_attr), "find_many", find_many)

    now = datetime.now(timezone.utc)
    asyncio.run(client.get_data(table_name=table_name, query_type="find_all", reset_at=now))

    _asserts_null_reset_is_due(_extract_reset_where(find_many))


def _key_row(token: str, budget_duration: Any = "30d"):
    """A key that is already due for a reset, shaped like a get_data() row."""
    now = datetime.now(timezone.utc)
    return type(
        "LiteLLM_VerificationToken",
        (),
        {
            "spend": 100.0,
            "budget_duration": budget_duration,
            "budget_reset_at": now - timedelta(hours=1),
            "token": token,
        },
    )


def _user_row(user_id: str, budget_duration: Any = "30d"):
    now = datetime.now(timezone.utc)
    return type(
        "LiteLLM_UserTable",
        (),
        {
            "spend": 100.0,
            "budget_duration": budget_duration,
            "budget_reset_at": now - timedelta(hours=1),
            "user_id": user_id,
        },
    )


def _team_row(team_id: str, budget_duration: Any = "30d"):
    now = datetime.now(timezone.utc)
    return type(
        "LiteLLM_TeamTable",
        (),
        {
            "spend": 100.0,
            "budget_duration": budget_duration,
            "budget_reset_at": now - timedelta(hours=1),
            "team_id": team_id,
        },
    )


# ---------------------------------------------------------------------------
# Chunked batches
# ---------------------------------------------------------------------------


class ChunkedPrismaClient(MockPrismaClient):
    """Replays a scripted sequence of get_data chunks per table.

    The last chunk repeats forever, so a phase that fails to terminate keeps
    seeing rows rather than quietly running out of data.
    """

    def __init__(self, chunks_by_table: Dict[str, List[List[Any]]]):
        super().__init__()
        self._chunks_by_table = chunks_by_table
        self.fetches_by_table: Dict[str, int] = {}

    async def get_data(self, table_name, query_type, **kwargs):
        self.get_data_calls.append({"table_name": table_name, "query_type": query_type, **kwargs})
        chunks = self._chunks_by_table.get(table_name)
        if not chunks:
            return []
        index = self.fetches_by_table.get(table_name, 0)
        self.fetches_by_table[table_name] = index + 1
        return chunks[min(index, len(chunks) - 1)]


def _chunked_job(chunks_by_table):
    client = ChunkedPrismaClient(chunks_by_table)
    return client, ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)


def _fetch_limits(client, table_name):
    return [call.get("limit") for call in client.get_data_calls if call["table_name"] == table_name]


def test_key_reset_walks_the_due_rows_one_chunk_at_a_time(monkeypatch):
    """Each chunk is fetched under a LIMIT and committed on its own batch, so a
    large backlog never becomes one giant transaction."""
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client, job = _chunked_job({"key": [[_key_row("k1"), _key_row("k2")], [_key_row("k3")]]})

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.fetches_by_table["key"] == 2
    assert _fetch_limits(client, "key") == [2, 2]
    assert len(client.db.batchers) == 2
    assert all(batcher.committed for batcher in client.db.batchers)
    assert [sum(call["op"] == "update_many" for call in batcher.calls) for batcher in client.db.batchers] == [2, 1]
    assert [w["where"]["token"] for w in _batch_writes(client, "key", op="update_many")] == ["k1", "k2", "k3"]


def test_key_reset_stops_after_a_chunk_shorter_than_the_batch_size(monkeypatch):
    """Fewer rows than the limit means the backlog is drained, so no follow-up
    query is worth issuing."""
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 5)
    client, job = _chunked_job({"key": [[_key_row("k1")]]})

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.fetches_by_table["key"] == 1


def test_key_reset_stops_when_a_full_chunk_advances_nothing(monkeypatch):
    """A key with no budget_duration keeps its past budget_reset_at, so the very
    same rows come back on the next fetch. Treating those writes as progress
    would re-read that chunk until the iteration cap, every tick."""
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    stuck_chunk = [_key_row("k1", budget_duration=None), _key_row("k2", budget_duration=None)]
    client, job = _chunked_job({"key": [stuck_chunk]})

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.fetches_by_table["key"] == 1


def test_key_reset_stops_when_the_fetch_fails(monkeypatch):
    """A phase whose query raises has made no progress; retrying it in a tight
    loop would just hammer a struggling database."""
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client, job = _chunked_job({"key": [[_key_row("k1"), _key_row("k2")]]})

    async def _boom(table_name, query_type, **kwargs):
        client.get_data_calls.append({"table_name": table_name, "query_type": query_type, **kwargs})
        raise RuntimeError("db is down")

    client.get_data = _boom

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert len(client.get_data_calls) == 1


def test_key_reset_is_capped_at_max_chunks_per_run(monkeypatch):
    """Backstop against a phase that keeps making progress forever: the run ends
    and the leftovers wait for the next tick."""
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 1)
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_MAX_CHUNKS_PER_RUN", 3)
    client, job = _chunked_job({"key": [[_key_row("k1")]]})

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.fetches_by_table["key"] == 3


@pytest.mark.parametrize(
    "phase, table_name, row_factory",
    [
        ("reset_budget_for_litellm_users", "user", lambda uid: _user_row(uid)),
        ("reset_budget_for_litellm_teams", "team", lambda tid: _team_row(tid)),
    ],
    ids=["users", "teams"],
)
def test_user_and_team_resets_are_chunked_too(monkeypatch, phase, table_name, row_factory):
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client, job = _chunked_job({table_name: [[row_factory("a"), row_factory("b")], [row_factory("c")]]})

    asyncio.run(getattr(job, phase)())

    assert client.fetches_by_table[table_name] == 2
    assert _fetch_limits(client, table_name) == [2, 2]
    assert len(client.db.batchers) == 2
    assert len(_batch_writes(client, table_name, op="update_many")) == 3


def test_budget_table_reset_walks_chunks_until_it_runs_dry(monkeypatch):
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client, job = _chunked_job({"budget": [[_budget_row("b1"), _budget_row("b2")], [_budget_row("b3")]]})

    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert client.fetches_by_table["budget"] == 2
    assert _fetch_limits(client, "budget") == [2, 2]
    assert len(client.db.batchers) == 2
    assert all(batcher.committed for batcher in client.db.batchers)
    assert [w["where"]["budget_id"] for w in _batch_writes(client, "budget", op="update_many")] == ["b1", "b2", "b3"]


def test_budget_table_reset_stops_when_a_full_chunk_advances_no_window(monkeypatch):
    """A tier with no budget_duration has its linked spend zeroed but keeps its
    past budget_reset_at, so it stays due. Counting those spend writes as
    progress would re-read the same chunk until the cap."""
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    stuck_chunk = [_budget_row("b1", budget_duration=None), _budget_row("b2", budget_duration=None)]
    client, job = _chunked_job({"budget": [stuck_chunk]})

    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert client.fetches_by_table["budget"] == 1
    assert _batch_writes(client, "budget", op="update_many") == []


def test_budget_table_reset_stops_when_the_cascade_fails(monkeypatch):
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client, job = _chunked_job({"budget": [[_budget_row("b1"), _budget_row("b2")]]})
    client.db = FailingCommitDB()

    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert client.fetches_by_table["budget"] == 1


# ---------------------------------------------------------------------------
# Progress means "no longer due", not "was written"
# ---------------------------------------------------------------------------


def test_key_reset_stops_when_the_new_reset_time_is_not_in_the_future(monkeypatch):
    """A "0s" budget_duration resolves to the current time, so the row is written
    and comes straight back on the next fetch. Treating a written row as progress
    burns the whole per-run chunk cap on rows that never move.
    """
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    stuck_chunk = [_key_row("k1", budget_duration="0s"), _key_row("k2", budget_duration="0s")]
    client, job = _chunked_job({"key": [stuck_chunk]})

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.fetches_by_table["key"] == 1
    assert len(_batch_writes(client, "key", op="update_many")) == 2


def test_budget_table_reset_stops_when_the_new_window_is_not_in_the_future(monkeypatch):
    """Same zero-length window on the budget tier: advancing it to now leaves it
    due, so the cascade must not report progress."""
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    stuck_chunk = [_budget_row("b1", budget_duration="0s"), _budget_row("b2", budget_duration="0s")]
    client, job = _chunked_job({"budget": [stuck_chunk]})

    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert client.fetches_by_table["budget"] == 1
    assert len(_batch_writes(client, "budget", op="update_many")) == 2


class PoisonRow:
    """A row the in-memory reset cannot write, like the DataError rows in #27730."""

    token = "poison"
    budget_duration = "30d"
    budget_reset_at = None

    def __setattr__(self, name: str, value: Any) -> None:
        raise RuntimeError("simulated failure resetting this row")


class RecordingServiceLogging:
    def __init__(self):
        self.success_calls: List[Dict[str, Any]] = []
        self.failure_calls: List[Dict[str, Any]] = []

    async def async_service_success_hook(self, **kwargs):
        self.success_calls.append(kwargs)

    async def async_service_failure_hook(self, **kwargs):
        self.failure_calls.append(kwargs)


class RecordingProxyLogging:
    def __init__(self):
        self.service_logging_obj = RecordingServiceLogging()


def _run_and_drain_hooks(make_coro):
    """The service hooks are fired as tasks; give them a turn before asserting."""

    async def _run():
        await make_coro()
        await asyncio.sleep(0.05)

    asyncio.run(_run())


def test_key_reset_keeps_paging_when_some_rows_in_a_chunk_fail(monkeypatch):
    """One row that cannot be reset must not cost the phase its remaining chunks:
    the rows that did reset are committed and are real progress, and the failure
    is reported instead of aborting the run.
    """
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client = ChunkedPrismaClient({"key": [[PoisonRow(), _key_row("k1")], [_key_row("k2")]]})
    logging_obj = RecordingProxyLogging()
    job = ResetBudgetJob(proxy_logging_obj=logging_obj, prisma_client=client)

    _run_and_drain_hooks(job.reset_budget_for_litellm_keys)

    assert client.fetches_by_table["key"] == 2
    assert [w["where"]["token"] for w in _batch_writes(client, "key", op="update_many")] == ["k1", "k2"]
    assert [call["call_type"] for call in logging_obj.service_logging_obj.failure_calls] == ["reset_budget_keys"]
    assert set(logging_obj.service_logging_obj.failure_calls[0]["event_metadata"]) == {"num_keys_found"}
    assert [call["call_type"] for call in logging_obj.service_logging_obj.success_calls] == ["reset_budget_keys"]


@pytest.mark.parametrize(
    "phase, table_name, row_factory, call_type",
    [
        ("reset_budget_for_litellm_users", "user", _user_row, "reset_budget_users"),
        ("reset_budget_for_litellm_teams", "team", _team_row, "reset_budget_teams"),
    ],
    ids=["users", "teams"],
)
def test_user_and_team_chunks_report_progress_despite_a_failed_row(
    monkeypatch, phase, table_name, row_factory, call_type
):
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    client = ChunkedPrismaClient({table_name: [[PoisonRow(), row_factory("a")], [row_factory("b")]]})
    logging_obj = RecordingProxyLogging()
    job = ResetBudgetJob(proxy_logging_obj=logging_obj, prisma_client=client)

    _run_and_drain_hooks(getattr(job, phase))

    assert client.fetches_by_table[table_name] == 2
    assert len(_batch_writes(client, table_name, op="update_many")) == 2
    assert [call["call_type"] for call in logging_obj.service_logging_obj.failure_calls] == [call_type]


class FakePodLockManager:
    """Stands in for the redis-backed PodLockManager.

    Lets a test pick which of the three states a pod lands in: it wins the
    lease, another pod already holds it, or redis cannot answer at all.
    """

    def __init__(self, *, acquired: bool, held_by_other: bool = False, has_redis: bool = True):
        self.redis_cache = MagicMock() if has_redis else None
        if self.redis_cache is not None:
            self.redis_cache.async_get_cache = AsyncMock(return_value="another-pod" if held_by_other else None)
        self._acquired = acquired
        self.acquire_calls: List[Dict[str, str | int | None]] = []
        self.release_calls: List[str] = []

    @staticmethod
    def get_redis_lock_key(cronjob_id: str) -> str:
        return f"cronjob_lock:{cronjob_id}"

    async def acquire_lock(self, cronjob_id: str, ttl: int | None = None) -> bool:
        self.acquire_calls.append({"cronjob_id": cronjob_id, "ttl": ttl})
        return self._acquired

    async def release_lock(self, cronjob_id: str) -> None:
        self.release_calls.append(cronjob_id)


def _make_leader_election_job(monkeypatch, pod_lock_manager):
    """A ResetBudgetJob wired to one lock manager, with every read observable.

    `prisma_client.get_data_calls` plus `prisma_client.db.query_raw` together
    cover every read the sweep makes, so a pod that skipped the tick leaves
    both untouched.
    """
    prisma_client = MockPrismaClient()
    prisma_client.db.query_raw = AsyncMock(return_value=[])

    fake_module = types.ModuleType("litellm.proxy.proxy_server")
    fake_module.spend_counter_store = FakeSpendCounters(redis=None).store()
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", fake_module)

    job = ResetBudgetJob(
        proxy_logging_obj=MockProxyLogging(),
        prisma_client=prisma_client,
        pod_lock_manager=pod_lock_manager,
    )
    return job, prisma_client


def _swept(prisma_client) -> bool:
    return bool(prisma_client.get_data_calls) or prisma_client.db.query_raw.await_count > 0


def test_reset_budget_sweeps_and_releases_when_it_wins_the_lease(monkeypatch):
    """The elected pod does the work and hands the lease back, so the next tick
    can elect any pod rather than waiting out the TTL."""
    lock = FakePodLockManager(acquired=True)
    job, prisma_client = _make_leader_election_job(monkeypatch, lock)

    asyncio.run(job.reset_budget())

    assert _swept(prisma_client)
    assert [call["cronjob_id"] for call in lock.acquire_calls] == [RESET_BUDGET_JOB_NAME]
    assert lock.release_calls == [RESET_BUDGET_JOB_NAME]


def test_reset_budget_does_nothing_when_another_pod_holds_the_lease(monkeypatch):
    """The whole point of the lease: a fleet must not multiply one sweep by its
    replica count. A pod that loses the election issues no query at all, and
    must not release a lease it never took."""
    lock = FakePodLockManager(acquired=False, held_by_other=True)
    job, prisma_client = _make_leader_election_job(monkeypatch, lock)

    asyncio.run(job.reset_budget())

    assert not _swept(prisma_client)
    assert lock.release_calls == []


def test_reset_budget_sweeps_unguarded_when_redis_cannot_answer(monkeypatch):
    """acquire_lock reports contention and an unreachable redis identically, so
    reading a failed acquire as contention would strand every expired budget at
    its cap on every pod for as long as redis is down. No holder means sweep."""
    lock = FakePodLockManager(acquired=False, held_by_other=False)
    job, prisma_client = _make_leader_election_job(monkeypatch, lock)

    asyncio.run(job.reset_budget())

    assert _swept(prisma_client)
    assert lock.release_calls == []


def test_reset_budget_sweeps_when_the_deployment_has_no_redis(monkeypatch):
    """A single-pod or redis-less deployment keeps its pre-election behavior."""
    lock = FakePodLockManager(acquired=False, has_redis=False)
    job, prisma_client = _make_leader_election_job(monkeypatch, lock)

    asyncio.run(job.reset_budget())

    assert _swept(prisma_client)
    assert lock.acquire_calls == []
    assert lock.release_calls == []


def test_reset_budget_sweeps_when_no_lock_manager_is_injected(monkeypatch):
    """Callers that construct the job without a lock manager still sweep."""
    job, prisma_client = _make_leader_election_job(monkeypatch, None)

    asyncio.run(job.reset_budget())

    assert _swept(prisma_client)


def test_reset_budget_releases_the_lease_when_a_phase_raises(monkeypatch):
    """A crash mid-sweep must not hold the lease for its whole TTL, which would
    stop every pod resetting budgets until it expired."""
    lock = FakePodLockManager(acquired=True)
    job, _ = _make_leader_election_job(monkeypatch, lock)

    async def boom() -> None:
        raise RuntimeError("phase exploded")

    monkeypatch.setattr(job, "reset_budget_for_litellm_keys", boom)

    with pytest.raises(RuntimeError):
        asyncio.run(job.reset_budget())

    assert lock.release_calls == [RESET_BUDGET_JOB_NAME]


def test_reset_budget_lease_outlives_one_scheduler_tick(monkeypatch):
    """A lease shorter than the gap between ticks expires mid-sweep and lets a
    second pod start sweeping, which is the amplification the lease removes."""
    lock = FakePodLockManager(acquired=True)
    job, _ = _make_leader_election_job(monkeypatch, lock)

    asyncio.run(job.reset_budget())

    assert lock.acquire_calls[0]["ttl"] == RESET_BUDGET_JOB_LOCK_TTL_SECONDS
    assert RESET_BUDGET_JOB_LOCK_TTL_SECONDS > PROXY_BUDGET_RESCHEDULER_MIN_TIME


class _SlowSweepPrismaClient(MockPrismaClient):
    """Each read of the sweep takes ``read_seconds``, half the reset lease's TTL unless a test picks otherwise, and
    ``on_read`` runs as a read starts, standing in for whatever else happens on the fleet meanwhile."""

    def __init__(
        self,
        store: ScriptedClockedLockStore,
        on_read: Callable[[str], Awaitable[None]],
        read_seconds: float = RESET_BUDGET_JOB_LOCK_TTL_SECONDS / 2,
    ):
        super().__init__()
        self.db.query_raw = AsyncMock(return_value=[])
        self._store = store
        self._on_read = on_read
        self._read_seconds = read_seconds

    async def get_data(self, table_name, query_type, **kwargs):
        self._store.now += self._read_seconds
        await self._on_read(table_name)
        return await super().get_data(table_name, query_type, **kwargs)


def _slow_sweep(
    store: ScriptedClockedLockStore,
    on_read: Callable[[str], Awaitable[None]],
    read_seconds: float = RESET_BUDGET_JOB_LOCK_TTL_SECONDS / 2,
):
    prisma_client = _SlowSweepPrismaClient(store, on_read, read_seconds)
    job = ResetBudgetJob(
        proxy_logging_obj=MockProxyLogging(),
        prisma_client=prisma_client,
        pod_lock_manager=PodLockManager(redis_cache=store),
        clock=lambda: store.now,
    )
    return job, prisma_client


def test_a_sweep_that_outruns_the_reset_lease_keeps_it_so_no_other_pod_starts_a_second(monkeypatch):
    """The tiers stay due until the cascade commits, so a second sweep started once the first one's lease lapsed
    would reset them again and zero the spend their new period has counted. The sweep renews the lease as it goes."""
    store = ScriptedClockedLockStore()
    other_pod, other_prisma_client = _make_leader_election_job(monkeypatch, PodLockManager(redis_cache=store))

    async def other_pod_ticks(table_name: str) -> None:
        if table_name == "budget":
            await other_pod.reset_budget()

    sweeping_pod, sweeping_prisma_client = _slow_sweep(store, other_pod_ticks)

    asyncio.run(sweeping_pod.reset_budget())

    assert "budget" in [call["table_name"] for call in sweeping_prisma_client.get_data_calls]
    assert not _swept(other_prisma_client)
    assert store.raw(PodLockManager.get_redis_lock_key(RESET_BUDGET_JOB_NAME)) is None


@dataclass
class _FlakyLockStore(ScriptedClockedLockStore):
    unreachable: bool = False

    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]:
        run = super().async_register_script(script)

        async def run_unless_unreachable(keys: Sequence[str], args: Sequence[object]) -> object:
            if self.unreachable:
                raise RedisConnectionError("Redis did not answer")
            return await run(keys=keys, args=args)

        return run_unless_unreachable

    async def async_get_cache(self, key: str, **kwargs: object) -> object:
        if self.unreachable:
            raise RedisConnectionError("Redis did not answer")
        return await super().async_get_cache(key, **kwargs)


def test_a_sweep_keeps_its_lease_through_one_renewal_redis_could_not_answer(monkeypatch):
    """A renewal that fails because Redis blipped is tried again on the sweep's next read, so the lease does not
    lapse and let another pod start a second sweep over tiers this one has not committed yet."""
    store = _FlakyLockStore()
    other_pod, other_prisma_client = _make_leader_election_job(monkeypatch, PodLockManager(redis_cache=store))

    async def redis_blips_then_other_pod_ticks(table_name: str) -> None:
        store.unreachable = table_name == "user"
        if table_name == "budget":
            await other_pod.reset_budget()

    sweeping_pod, sweeping_prisma_client = _slow_sweep(
        store, redis_blips_then_other_pod_ticks, read_seconds=RESET_BUDGET_JOB_LOCK_TTL_SECONDS / 4
    )

    asyncio.run(sweeping_pod.reset_budget())

    assert "budget" in [call["table_name"] for call in sweeping_prisma_client.get_data_calls]
    assert not _swept(other_prisma_client)


def test_a_sweep_whose_lease_was_taken_over_finishes_and_leaves_the_new_holders_lease(monkeypatch):
    """A sweep that lost its lease to another pod still finishes its budgets, and leaves that pod's lease to run out
    on its own schedule rather than renewing or releasing it."""
    _make_leader_election_job(monkeypatch, None)
    store = ScriptedClockedLockStore()
    lock_key = PodLockManager.get_redis_lock_key(RESET_BUDGET_JOB_NAME)
    new_holder = PodLockManager(redis_cache=store)

    async def lease_taken_over(table_name: str) -> None:
        if table_name == "user":
            await store.async_delete_cache(lock_key)
            await new_holder.acquire_lock(RESET_BUDGET_JOB_NAME, ttl=RESET_BUDGET_JOB_LOCK_TTL_SECONDS * 10)

    sweeping_pod, sweeping_prisma_client = _slow_sweep(store, lease_taken_over)

    asyncio.run(sweeping_pod.reset_budget())

    assert "budget" in [call["table_name"] for call in sweeping_prisma_client.get_data_calls]
    assert store.raw(lock_key) == json.dumps(new_holder.pod_id)
    assert store.expires_at[lock_key] == RESET_BUDGET_JOB_LOCK_TTL_SECONDS * 11


def _window_row(source_id_column: str, row_id: str, reset_at: datetime) -> Dict[str, Any]:
    return {
        source_id_column: row_id,
        "budget_limits": [{"budget_duration": "1h", "reset_at": reset_at.isoformat(), "max_budget": 10}],
    }


def _paginating_window_job(monkeypatch, pages_by_table: Dict[str, List[List[Dict[str, Any]]]]):
    """Serve each table a canned sequence of pages and record every query.

    Returns (job, calls) where calls is a list of (sql, cursor, limit).
    """
    prisma_client = _window_prisma_client()
    remaining = {table: list(pages) for table, pages in pages_by_table.items()}
    calls: List[Dict[str, Any]] = []

    async def fake_query_raw(query: str, *args, **kwargs):
        table = "key" if '"LiteLLM_VerificationToken"' in query else "team"
        calls.append({"table": table, "sql": query, "cursor": args[0], "limit": args[1]})
        pages = remaining[table]
        return pages.pop(0) if pages else []

    prisma_client.db.query_raw = AsyncMock(side_effect=fake_query_raw)

    fake_module = types.ModuleType("litellm.proxy.proxy_server")
    fake_module.spend_counter_store = FakeSpendCounters(redis=None).store()
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", fake_module)

    job = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=prisma_client)
    return job, calls


def test_reset_budget_windows_pages_by_cursor_instead_of_reading_the_table(monkeypatch):
    """The window scan used to read every row carrying budget_limits in one
    statement, so its memory and its statement cost grew with the deployment's
    key count. It now walks pages, and each page resumes past the last row.
    """
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    past = datetime.utcnow() - timedelta(hours=2)
    job, calls = _paginating_window_job(
        monkeypatch,
        {
            "key": [
                [_window_row("token", "k1", past), _window_row("token", "k2", past)],
                [_window_row("token", "k3", past)],
            ],
            "team": [[]],
        },
    )

    asyncio.run(job.reset_budget_windows())

    key_calls = [call for call in calls if call["table"] == "key"]
    assert [call["cursor"] for call in key_calls] == ["", "k2"], "second page must resume past the last row read"
    assert {call["limit"] for call in key_calls} == {2}
    assert all("LIMIT $2" in call["sql"] for call in key_calls)
    # the short second page ends the scan; a third query would re-read forever
    assert len(key_calls) == 2


def test_reset_budget_windows_pages_to_the_end_of_a_large_table(monkeypatch):
    """The scan must reach the last row within one tick.

    Capping the pages per run would need a resume position, and that position
    cannot live in the process: the lease is released after every sweep, so a
    later tick can elect a pod whose position is unset, restart at the first
    row, and leave the tail pinned at its cap forever. Paging alone bounds the
    memory, so the walk runs to completion instead.
    """
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 1)
    # the table needs far more pages than any per-run cap would allow, so a
    # capped walk stops short and only an uncapped one reaches the last row
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_MAX_CHUNKS_PER_RUN", 3)
    past = datetime.utcnow() - timedelta(hours=2)
    rows = [_window_row("token", f"k{i:03d}", past) for i in range(1, 26)]
    job, visited = _cursor_paginating_window_job(monkeypatch, rows)

    asyncio.run(job.reset_budget_windows())

    assert visited == [f"k{i:03d}" for i in range(1, 26)], visited


def test_reset_budget_windows_survives_one_table_failing(monkeypatch):
    """A broken key scan must not cost the team scan its sweep."""
    prisma_client = MagicMock()

    async def fake_query_raw(query: str, *args, **kwargs):
        if '"LiteLLM_VerificationToken"' in query:
            raise RuntimeError("key scan exploded")
        return []

    prisma_client.db.query_raw = AsyncMock(side_effect=fake_query_raw)
    fake_module = types.ModuleType("litellm.proxy.proxy_server")
    fake_module.spend_counter_store = FakeSpendCounters(redis=None).store()
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", fake_module)
    job = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=prisma_client)

    asyncio.run(job.reset_budget_windows())

    queried = [call.args[0] for call in prisma_client.db.query_raw.await_args_list]
    assert any('"LiteLLM_TeamTable"' in sql for sql in queried)


def test_row_payloads_stay_out_of_reset_job_event_metadata(monkeypatch):
    """Every found and updated row used to be JSON-serialized into the service
    hook's metadata on every chunk, on the event loop, whether or not any
    consumer read it. Only the counts are reported now."""
    client = ChunkedPrismaClient({"key": [[_key_row("k1"), _key_row("k2")]]})
    logging_obj = RecordingProxyLogging()
    job = ResetBudgetJob(proxy_logging_obj=logging_obj, prisma_client=client)

    _run_and_drain_hooks(job.reset_budget_for_litellm_keys)

    metadata = logging_obj.service_logging_obj.success_calls[0]["event_metadata"]
    assert metadata["num_keys_found"] == 2
    assert metadata["num_keys_updated"] == 2
    assert {"keys_found", "keys_updated", "keys_failed"}.isdisjoint(metadata)
    assert all(isinstance(value, int) for value in metadata.values()), metadata


def test_debug_row_dump_is_deferred_until_a_record_is_emitted():
    """`logger.debug("%s", json.dumps(rows))` serializes before the logger drops
    the record, so the sweep paid for a full dump of every chunk at any log
    level. The wrapper defers the work to the formatter."""
    serialized = []

    class Tracked:
        def __repr__(self) -> str:
            serialized.append("serialized")
            return "tracked"

    lazy = reset_budget_job_module._LazyJson([Tracked()])
    assert serialized == [], "constructing the wrapper must not serialize"

    assert "tracked" in str(lazy)
    assert serialized == ["serialized"]


def _cursor_paginating_window_job(monkeypatch, key_rows: List[Dict[str, Any]]):
    """Serve real keyset pages out of one ordered table, honouring the cursor.

    Unlike the canned-page helper above, this models the database: a page is
    whatever rows sort after the cursor, so a scan that forgets its cursor
    genuinely re-reads the same prefix.
    """
    prisma_client = _window_prisma_client()
    ordered = sorted(key_rows, key=lambda r: r["token"])
    visited: List[str] = []

    async def fake_query_raw(query: str, *args, **kwargs):
        if '"LiteLLM_VerificationToken"' not in query:
            return []
        cursor, limit = args[0], args[1]
        page = [row for row in ordered if row["token"] > cursor][:limit]
        visited.extend(row["token"] for row in page)
        return page

    prisma_client.db.query_raw = AsyncMock(side_effect=fake_query_raw)

    fake_module = types.ModuleType("litellm.proxy.proxy_server")
    fake_module.spend_counter_store = FakeSpendCounters(redis=None).store()
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", fake_module)

    job = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=prisma_client)
    return job, visited


def test_every_tick_sweeps_the_whole_window_table_whichever_pod_won(monkeypatch):
    """Coverage must not depend on which pod was elected.

    The lease is released after each sweep, so consecutive ticks routinely run
    on different pods. A scan carrying a resume position in process memory would
    have a fresh pod start over at the first row, so rows past one run's reach
    would never be swept by anyone. Two independent job instances, standing in
    for two pods, must each cover the table end to end.
    """
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_MAX_CHUNKS_PER_RUN", 2)
    past = datetime.utcnow() - timedelta(hours=2)
    rows = [_window_row("token", f"k{i:03d}", past) for i in range(1, 12)]
    expected = [f"k{i:03d}" for i in range(1, 12)]

    pod_a, visited_a = _cursor_paginating_window_job(monkeypatch, rows)
    pod_b, visited_b = _cursor_paginating_window_job(monkeypatch, rows)

    asyncio.run(pod_a.reset_budget_windows())
    asyncio.run(pod_b.reset_budget_windows())

    assert visited_a == expected, visited_a
    assert visited_b == expected, visited_b


class FlakyPrismaClient(MockPrismaClient):
    """A client whose first N reads (or first N batch commits) fail with a
    transport error, and which records every reconnect attempt.
    """

    def __init__(self, *, read_failures: int = 0, commit_failures: int = 0, error: Exception | None = None):
        super().__init__()
        self.reconnect_reasons: List[str] = []
        self.read_attempts: int = 0
        self.commit_attempts: int = 0
        self._read_failures = read_failures
        self._commit_failures = commit_failures
        self._error = error or httpx.ConnectError("All connection attempts failed")

        outer = self
        original_batch = self.db.batch_

        def _batch_():
            batcher = original_batch()
            batch_commit = batcher.commit

            async def _maybe_failing_commit():
                outer.commit_attempts += 1
                if outer._commit_failures > 0:
                    outer._commit_failures -= 1
                    raise outer._error
                return await batch_commit()

            batcher.commit = _maybe_failing_commit
            return batcher

        self.db.batch_ = _batch_

    async def attempt_db_reconnect(self, *, reason, timeout_seconds=None, lock_timeout_seconds=None) -> bool:
        self.reconnect_reasons.append(reason)
        return True

    async def get_data(self, table_name, query_type, **kwargs):
        self.read_attempts += 1
        if self._read_failures > 0:
            self._read_failures -= 1
            raise self._error
        return await super().get_data(table_name, query_type, **kwargs)


def _due_row(table: str, identifier: str):
    now = datetime.now(timezone.utc)
    id_field = {"key": "token", "user": "user_id", "team": "team_id"}[table]
    return type(
        "Row",
        (),
        {
            "spend": _DUE_ROW_SPEND,
            "budget_duration": "30d",
            "budget_reset_at": now - timedelta(seconds=1),
            id_field: identifier,
        },
    )


@pytest.mark.parametrize(
    "phase, table_name, reason",
    [
        ("reset_budget_for_litellm_keys", "key", "reset_budget_read_keys_failure"),
        ("reset_budget_for_litellm_users", "user", "reset_budget_read_users_failure"),
        ("reset_budget_for_litellm_teams", "team", "reset_budget_read_teams_failure"),
    ],
    ids=["keys", "users", "teams"],
)
def test_transient_transport_error_on_read_reconnects_and_still_resets(phase, table_name, reason):
    """A dropped connection on the read must cost one reconnect-and-retry, not
    the whole tick (LIT-5372). Pre-fix the httpx.ConnectError was swallowed and
    the phase reset nothing until the next tick, 10 minutes later.
    """
    client = FlakyPrismaClient(read_failures=1)
    client.data[table_name] = [_due_row(table_name, "row-1")]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(getattr(job, phase)())

    assert client.reconnect_reasons == [reason]
    assert len(_batch_writes(client, table_name, op="update_many")) == 1


@pytest.mark.parametrize(
    "phase, table_name, reason",
    [
        ("reset_budget_for_litellm_keys", "key", "reset_budget_write_keys_failure"),
        ("reset_budget_for_litellm_users", "user", "reset_budget_write_users_failure"),
        ("reset_budget_for_litellm_teams", "team", "reset_budget_write_teams_failure"),
    ],
    ids=["keys", "users", "teams"],
)
def test_connect_error_on_write_reconnects_and_commits(phase, table_name, reason):
    """A ConnectError proves the commit never reached the database, so replaying
    it cannot double-apply anything: the rows still get reset on this tick.
    """
    client = FlakyPrismaClient(commit_failures=1)
    client.data[table_name] = [_due_row(table_name, "row-1")]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(getattr(job, phase)())

    assert client.reconnect_reasons == [reason]
    assert client.commit_attempts == 2
    assert len(_batch_writes(client, table_name, op="update_many")) == 1


@pytest.mark.parametrize("ambiguous_error_name", ["ReadError", "ReadTimeout"])
def test_ambiguous_transport_error_on_write_is_not_replayed(ambiguous_error_name):
    """A post-send transport error leaves the commit outcome unknown. Since the
    reset zeroes spend unconditionally, replaying it would erase spend accrued
    after a commit that actually landed, so only reads may retry these.
    """
    client = FlakyPrismaClient(
        commit_failures=1,
        error=getattr(httpx, ambiguous_error_name)("ambiguous"),
    )
    client.data["key"] = [_due_row("key", "tok-1")]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.reconnect_reasons == []
    assert client.commit_attempts == 1


@pytest.mark.parametrize("ambiguous_error_name", ["ReadError", "ReadTimeout"])
def test_ambiguous_transport_error_on_read_still_retries(ambiguous_error_name):
    """Reads have nothing to double-apply, so the full transport class retries."""
    client = FlakyPrismaClient(read_failures=1, error=getattr(httpx, ambiguous_error_name)("ambiguous"))
    client.data["key"] = [_due_row("key", "tok-1")]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.reconnect_reasons == ["reset_budget_read_keys_failure"]
    assert len(_batch_writes(client, "key", op="update_many")) == 1


def test_transport_error_on_budget_cascade_read_reconnects_and_commits():
    client = FlakyPrismaClient(read_failures=1)
    budget = _budget_row(budget_id="b-1", budget_duration="1d")
    client.data["budget"] = [budget]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert client.reconnect_reasons == ["reset_budget_read_budgets_failure"]
    assert [w["where"]["budget_id"] for w in _batch_writes(client, "budget", op="update_many")] == ["b-1"]


def test_non_transport_error_still_surfaces_without_a_reconnect():
    """A UniqueViolationError means the DB is reachable and the statement was
    refused, so reconnecting would be pointless: the phase must fail as before.
    """
    client = FlakyPrismaClient(read_failures=1, error=prisma.errors.UniqueViolationError(MagicMock()))
    client.data["key"] = [_due_row("key", "tok-1")]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.reconnect_reasons == []
    assert client.read_attempts == 1
    assert _batch_writes(client, "key") == []


def test_transport_error_that_outlives_the_reconnect_is_not_retried_forever():
    client = FlakyPrismaClient(read_failures=2)
    client.data["key"] = [_due_row("key", "tok-1")]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.reconnect_reasons == ["reset_budget_read_keys_failure"]
    assert client.read_attempts == 2
    assert _batch_writes(client, "key") == []


def test_transport_error_on_window_read_reconnects_and_still_resets(monkeypatch):
    """The raw per-window queries are reads too, so a blip there must not cost
    the whole window-reset phase."""
    expired = (datetime.utcnow() - timedelta(minutes=5)).isoformat() + "Z"
    key_rows = [{"token": "sk-expired", "budget_limits": [{"budget_duration": "1d", "reset_at": expired}]}]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=key_rows, team_rows=[])
    reconnect_reasons: List[str] = []
    good_query_raw = prisma_client.db.query_raw

    async def failing_once_query_raw(query: str, *args, **kwargs):
        if '"LiteLLM_VerificationToken"' in query and not reconnect_reasons:
            raise httpx.ConnectError("All connection attempts failed")
        return await good_query_raw(query, *args, **kwargs)

    async def record_reconnect(*, reason, timeout_seconds=None, lock_timeout_seconds=None) -> bool:
        reconnect_reasons.append(reason)
        return True

    prisma_client.db.query_raw = AsyncMock(side_effect=failing_once_query_raw)
    prisma_client.attempt_db_reconnect = record_reconnect

    asyncio.run(job.reset_budget_windows())

    assert reconnect_reasons == ["reset_budget_read_key_windows_failure"]
    assert len(_window_cas_writes(prisma_client)) == 1


def test_connect_error_on_window_write_reconnects_and_writes(monkeypatch):
    expired = (datetime.utcnow() - timedelta(minutes=5)).isoformat() + "Z"
    team_rows = [{"team_id": "team-expired", "budget_limits": [{"budget_duration": "1d", "reset_at": expired}]}]
    job, prisma_client, _ = _make_reset_budget_windows_job(monkeypatch, key_rows=[], team_rows=team_rows)
    reconnect_reasons: List[str] = []

    async def failing_once_update(query: str, *args: object) -> int:
        if not reconnect_reasons:
            raise httpx.ConnectError("All connection attempts failed")
        return 1

    async def record_reconnect(*, reason, timeout_seconds=None, lock_timeout_seconds=None) -> bool:
        reconnect_reasons.append(reason)
        return True

    prisma_client.db.execute_raw = AsyncMock(side_effect=failing_once_update)
    prisma_client.attempt_db_reconnect = record_reconnect

    asyncio.run(job.reset_budget_windows())

    assert reconnect_reasons == ["reset_budget_write_team_windows_failure"]
    assert len(_window_cas_writes(prisma_client)) == 2
    assert len(_window_spend_rolls(prisma_client)) == 1


_DUE_ROW_SPEND = 42.0
_SPEND_ACCRUED_AFTER_COMMIT = 7.5


class AmbiguousCommitClient(MockPrismaClient):
    """A client whose batch commit lands in the database and only then fails in transit."""

    def __init__(self, *, error: Exception, spend_accrued_after_commit: float):
        super().__init__()
        self.key_spend: float = _DUE_ROW_SPEND
        self.commit_attempts: int = 0
        self.reconnect_reasons: list[str] = []

        outer = self
        original_batch = self.db.batch_

        def _batch_():
            batcher = original_batch()
            batch_commit = batcher.commit

            async def _commit_then_lose_the_response():
                outer.commit_attempts += 1
                result = await batch_commit()
                for call in batcher.calls:
                    if call["table"] != "key":
                        continue
                    spend_field = call["data"].get("spend")
                    if isinstance(spend_field, dict):
                        outer.key_spend -= spend_field["decrement"]
                    elif spend_field == 0:
                        outer.key_spend = 0.0
                if outer.commit_attempts > 1:
                    return result
                outer.key_spend += spend_accrued_after_commit
                raise error

            batcher.commit = _commit_then_lose_the_response
            return batcher

        self.db.batch_ = _batch_

    async def attempt_db_reconnect(self, *, reason, timeout_seconds=None, lock_timeout_seconds=None) -> bool:
        self.reconnect_reasons.append(reason)
        return True


@pytest.mark.parametrize(
    "error, expected_commits, expected_spend, expected_reconnects",
    [
        (httpx.ReadError("response lost in transit"), 1, _SPEND_ACCRUED_AFTER_COMMIT, []),
        (httpx.ReadTimeout("response lost in transit"), 1, _SPEND_ACCRUED_AFTER_COMMIT, []),
        (
            httpx.ConnectError("never left the client"),
            2,
            _SPEND_ACCRUED_AFTER_COMMIT - _DUE_ROW_SPEND,
            ["reset_budget_write_keys_failure"],
        ),
    ],
    ids=["read_error", "read_timeout", "connect_error_erasure_control"],
)
def test_ambiguous_commit_replay_does_not_erase_newly_accrued_spend(
    error, expected_commits, expected_spend, expected_reconnects
):
    """Replaying a commit that already landed erases spend accrued since it landed."""
    client = AmbiguousCommitClient(error=error, spend_accrued_after_commit=_SPEND_ACCRUED_AFTER_COMMIT)
    client.data["key"] = [_due_row("key", "tok-1")]
    job = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=client)

    asyncio.run(job.reset_budget_for_litellm_keys())

    assert client.key_spend == expected_spend
    assert client.commit_attempts == expected_commits
    assert client.reconnect_reasons == expected_reconnects


# ---------------------------------------------------------------------------
# Budget rollover (LIT-3085): overage beyond max_budget carries into the next
# window instead of being forgiven
# ---------------------------------------------------------------------------


@pytest.fixture
def rollover_enabled(monkeypatch):
    import litellm

    monkeypatch.setattr(litellm, "budget_rollover", True)


@pytest.mark.parametrize(
    "run_phase, table, id_field, id_value, row_factory",
    [
        (
            lambda job: job.reset_budget_for_litellm_keys(),
            "key",
            "token",
            "tok-roll",
            lambda now: type(
                "Key",
                (),
                {
                    "spend": 150.0,
                    "max_budget": 100.0,
                    "budget_duration": "1d",
                    "budget_reset_at": now,
                    "token": "tok-roll",
                },
            ),
        ),
        (
            lambda job: job.reset_budget_for_litellm_users(),
            "user",
            "user_id",
            "user-roll",
            lambda now: type(
                "User",
                (),
                {
                    "spend": 150.0,
                    "max_budget": 100.0,
                    "budget_duration": "30d",
                    "budget_reset_at": now,
                    "user_id": "user-roll",
                },
            ),
        ),
        (
            lambda job: job.reset_budget_for_litellm_teams(),
            "team",
            "team_id",
            "team-roll",
            lambda now: type(
                "Team",
                (),
                {
                    "spend": 150.0,
                    "max_budget": 100.0,
                    "budget_duration": "1mo",
                    "budget_reset_at": now,
                    "team_id": "team-roll",
                },
            ),
        ),
    ],
)
def test_direct_reset_carries_overage_when_rollover_enabled(
    rollover_enabled,
    reset_budget_job,
    mock_prisma_client,
    monkeypatch,
    run_phase,
    table,
    id_field,
    id_value,
    row_factory,
):
    """spend=150 against max_budget=100 must decrement by the cap (leaving 50)
    rather than zero the row, and the spend counter must be seeded with 50."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    now = datetime.now(timezone.utc)
    mock_prisma_client.data[table] = [row_factory(now)]

    asyncio.run(run_phase(reset_budget_job))

    writes = _batch_writes(mock_prisma_client, table)
    assert len(writes) == 1
    assert writes[0]["where"] == {id_field: id_value, "budget_reset_at": now}
    assert writes[0]["data"]["spend"] == {"decrement": 100.0}
    assert writes[0]["data"]["budget_reset_at"] > now
    counter_prefix = {"key": "spend:key", "user": "spend:user", "team": "spend:team"}[table]
    assert f"{counter_prefix}:{id_value}" in counter_cache.deleted()


def test_direct_reset_zeroes_under_budget_row_even_with_rollover(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    now = datetime.now(timezone.utc)
    mock_prisma_client.data["key"] = [
        type(
            "Key",
            (),
            {"spend": 40.0, "max_budget": 100.0, "budget_duration": "1d", "budget_reset_at": now, "token": "tok-under"},
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    assert _batch_writes(mock_prisma_client, "key")[0]["data"]["spend"] == {"decrement": 40.0}
    assert "spend:key:tok-under" in counter_cache.deleted()


def test_direct_reset_zeroes_row_without_max_budget_even_with_rollover(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    """No cap means nothing to carry against: reset to zero as before."""
    _make_counter_invalidation_job(monkeypatch)
    now = datetime.now(timezone.utc)
    mock_prisma_client.data["key"] = [
        type(
            "Key",
            (),
            {"spend": 150.0, "max_budget": None, "budget_duration": "1d", "budget_reset_at": now, "token": "tok-nocap"},
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_keys())

    assert _batch_writes(mock_prisma_client, "key")[0]["data"]["spend"] == {"decrement": 150.0}


def test_budget_cascade_carries_overage_per_tier_when_rollover_enabled(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    """A team member 5 over the tier cap keeps a spend of 5 in the next window:
    the cascade decrements over-cap rows by the cap, zeroes the rest, and seeds
    the spend counter with the carried amount."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    budget = _budget_row(budget_id="budget-roll", budget_duration="7d", max_budget=10.0)
    mock_prisma_client.data["budget"] = [budget]
    membership = type(
        "Membership",
        (),
        {"user_id": "member-1", "team_id": "team-1", "spend": 15.0, "budget_id": "budget-roll"},
    )
    mock_prisma_client.db.litellm_teammembership.set_find_many_results([membership])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    membership_writes = _batch_writes(mock_prisma_client, "team_membership")
    assert {
        "table": "team_membership",
        "op": "update_many",
        "where": {"budget_id": "budget-roll", "spend": {"gt": 10.0}},
        "data": {"spend": {"decrement": 10.0}, "budget_period_start": budget.budget_reset_at},
    } in membership_writes
    assert {
        "table": "team_membership",
        "op": "update_many",
        "where": {"budget_id": "budget-roll", "spend": {"gt": 0, "lte": 10.0}},
        "data": {"spend": 0, "budget_period_start": budget.budget_reset_at},
    } in membership_writes
    assert "spend:team_member:member-1:team-1" in counter_cache.deleted()


def test_budget_cascade_floors_membership_total_spend_before_zeroing_spend(
    rollover_enabled: None,
    reset_budget_job: ResetBudgetJob,
    mock_prisma_client: MockPrismaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Membership rows written before total_spend existed hold their history only in
    spend. The cascade lifts total_spend to spend for the expiring tier's rows, in the
    same batch and ahead of the zero/decrement, so the reset cannot erase it."""
    _make_counter_invalidation_job(monkeypatch)
    budget: Final = _budget_row(budget_id="budget-legacy", budget_duration="7d", max_budget=10.0)
    mock_prisma_client.data["budget"] = [budget]
    membership: Final = type(
        "Membership",
        (),
        {"user_id": "member-1", "team_id": "team-1", "spend": 15.0, "budget_id": "budget-legacy"},
    )
    mock_prisma_client.db.litellm_teammembership.set_find_many_results([membership])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    writes: Final = mock_prisma_client.db.batch_calls
    repair_index: Final = next(i for i, call in enumerate(writes) if call["op"] == "execute_raw")
    first_membership_reset: Final = next(i for i, call in enumerate(writes) if call["table"] == "team_membership")
    assert repair_index < first_membership_reset, writes
    assert writes[repair_index]["args"] == (["budget-legacy"],)
    assert mock_prisma_client.db.batchers[-1].committed


def test_budget_cascade_carries_enduser_overage_when_rollover_enabled(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    _make_counter_invalidation_job(monkeypatch)
    budget = _budget_row(budget_id="budget-roll", budget_duration="1d", max_budget=10.0)
    mock_prisma_client.data["budget"] = [budget]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [type("EndUser", (), {"spend": 15.0, "user_id": "enduser-roll", "budget_id": "budget-roll"})]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    enduser_writes = _enduser_writes(mock_prisma_client)
    assert {
        "table": "enduser",
        "op": "update_many",
        "where": {"user_id": {"in": ["enduser-roll"]}, "spend": {"gt": 10.0}},
        "data": {"spend": {"decrement": 10.0}, "budget_period_start": budget.budget_reset_at},
    } in enduser_writes
    assert {
        "table": "enduser",
        "op": "update_many",
        "where": {"user_id": {"in": ["enduser-roll"]}, "spend": {"gt": 0, "lte": 10.0}},
        "data": {"spend": 0, "budget_period_start": budget.budget_reset_at},
    } in enduser_writes


def test_budget_cascade_carries_default_tier_enduser_counter_when_rollover_enabled(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch
):
    """An end user on the default budget (no budget_id on its row) 5 over the cap
    keeps a counter of 5 in the next window and loses its cached object."""
    import litellm

    counter_cache: Final = _make_counter_invalidation_job(monkeypatch)
    monkeypatch.setattr(litellm, "max_end_user_budget_id", "default-enduser-budget")
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="default-enduser-budget", budget_duration="1d", max_budget=10.0)
    ]
    implicit_enduser: Final = type(
        "EndUserRow",
        (),
        {
            "spend": 15.0,
            "user_id": "enduser-implicit",
            "budget_id": None,
            "model_dump": lambda self=None: {
                "spend": 15.0,
                "user_id": "enduser-implicit",
                "budget_id": None,
                "blocked": False,
            },
        },
    )
    mock_prisma_client.db.litellm_endusertable.set_find_many_results([implicit_enduser])

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert "spend:end_user:enduser-implicit" in counter_cache.deleted()
    deleted: Final = {
        call.kwargs.get("key") for call in counter_cache.user_api_key_cache.async_delete_cache.await_args_list
    }
    assert "end_user_id:enduser-implicit" in deleted


def _replay_spend_writes(writes, spend):
    """Apply the queued update_many statements in order, the way the DB
    transaction executes them, and return the row's final spend."""
    for write in writes:
        condition = write["where"].get("spend")
        if isinstance(condition, dict):
            if "gt" in condition and not spend > condition["gt"]:
                continue
            if "lte" in condition and not spend <= condition["lte"]:
                continue
        payload = write["data"]["spend"]
        spend = payload if not isinstance(payload, dict) else spend - payload["decrement"]
    return spend


@pytest.mark.parametrize("table", ["team_membership", "enduser"])
def test_cascade_rollover_writes_survive_sequential_execution(
    rollover_enabled, reset_budget_job, mock_prisma_client, monkeypatch, table
):
    """The statements run one after another inside a transaction, so a
    decrement-then-zero order would re-match the decremented row (now in the
    0..cap range) and erase the carried spend. Replaying the writes in queue
    order must leave the overage, for any spend between cap and twice the cap."""
    _make_counter_invalidation_job(monkeypatch)
    budget = _budget_row(budget_id="budget-roll", budget_duration="7d", max_budget=10.0)
    mock_prisma_client.data["budget"] = [budget]
    membership = type(
        "Membership",
        (),
        {"user_id": "member-1", "team_id": "team-1", "spend": 15.0, "budget_id": "budget-roll"},
    )
    mock_prisma_client.db.litellm_teammembership.set_find_many_results([membership])
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [type("EndUser", (), {"spend": 15.0, "user_id": "enduser-roll", "budget_id": "budget-roll"})]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    writes = _enduser_writes(mock_prisma_client) if table == "enduser" else _batch_writes(mock_prisma_client, table)
    assert _replay_spend_writes(writes, 15.0) == 5.0
    assert _replay_spend_writes(writes, 8.0) == 0
    assert _replay_spend_writes(writes, 25.0) == 15.0


_CLOSED_WINDOW: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def ticking_reset_clock(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Each clock read lands one second after the last, so every closed window
    is due and each sweep's next window is later than the one before. Setting
    ``skipped`` moves every later read forward, like days passing between sweeps."""
    from litellm.proxy.common_utils import timezone_utils

    seconds: Final = itertools.count()
    clock: Final = types.SimpleNamespace(skipped=timedelta(0))

    class _TickingClock(datetime):
        @classmethod
        def now(cls, tz=None):
            moment: Final = _CLOSED_WINDOW + timedelta(days=31, seconds=next(seconds)) + clock.skipped
            return moment if tz is None else moment.astimezone(tz)

    monkeypatch.setattr(reset_budget_job_module, "datetime", _TickingClock)
    monkeypatch.setattr(timezone_utils, "datetime", _TickingClock)
    return clock

_Cell = float | str | datetime | dict[str, "_Cell"] | None


def _compare(value: _Cell, op: str, arg: object) -> bool:
    if value is None:
        return False
    match op:
        case "in":
            return value in cast(list[_Cell], arg)
        case "gt":
            return cast(float, value) > cast(float, arg)
        case "lte":
            return cast(float, value) <= cast(float, arg)
        case "lt":
            return cast(datetime, value) < cast(datetime, arg)
        case "not":
            return value != arg
        case "is":
            return _row_matches(cast(dict[str, _Cell], value), cast(dict[str, object], arg))
        case _:
            raise AssertionError(f"filter {op!r} is not modelled")


def _row_matches(row: dict[str, _Cell], where: dict[str, object]) -> bool:
    """Prisma's where, with SQL NULL semantics: a comparison against NULL never matches."""
    return all(_field_matches(row, field, condition) for field, condition in where.items())


def _field_matches(row: dict[str, _Cell], field: str, condition: object) -> bool:
    match field, condition:
        case "AND", list():
            return all(_row_matches(row, clause) for clause in condition)
        case "OR", list():
            return any(_row_matches(row, clause) for clause in condition)
        case _, dict():
            return all(_compare(row.get(field), op, arg) for op, arg in condition.items())
        case _:
            return row.get(field) == condition


_Value = TypeVar("_Value")


async def _async_value(value: _Value) -> _Value:
    return value


class _EndUserLedger:
    """The end-user, customer member and budget tables a budget-tier reset reads and writes.

    Each batch commits atomically, and ``fail_commit`` names the one commit
    (1-based) that raises instead, like a lock timeout. Every write to a tier
    moves its ``updated_at`` forward, like Prisma's ``@updatedAt``, which gives
    every write in one batch the same time. The read replica never catches up
    on the budget table, so only writer reads see a tier's writes."""

    def __init__(
        self,
        budgets: dict[str, tuple[float | None, datetime | None]],
        endusers: dict[str, tuple[str | None, float, datetime | None]],
        orgs: dict[str, tuple[str, float]] | None = None,
        members: dict[str, tuple[str, float, str | None, datetime | None]] | None = None,
    ):
        self._write_times = (_UNEDITED_TIER + timedelta(seconds=second) for second in itertools.count())
        self.budgets = {
            budget_id: types.SimpleNamespace(
                budget_id=budget_id,
                max_budget=max_budget,
                rollover_max_budget=None,
                budget_duration="1d",
                budget_reset_at=window,
                budget_reset_count=0,
                created_at=_UNEDITED_TIER,
                updated_at=next(self._write_times),
            )
            for budget_id, (max_budget, window) in budgets.items()
        }
        self.rows: dict[str, dict[str, _Cell]] = {
            user_id: {"user_id": user_id, "budget_id": budget_id, "spend": spend, "spend_reset_window": stamp}
            for user_id, (budget_id, spend, stamp) in endusers.items()
        }
        self.orgs: dict[str, dict[str, _Cell]] = {
            org_id: {"organization_id": org_id, "budget_id": budget_id, "spend": spend}
            for org_id, (budget_id, spend) in (orgs or {}).items()
        }
        self.members: dict[str, dict[str, _Cell]] = {
            member_id: {
                "customer_member_id": member_id,
                "budget_id": budget_id,
                "spend": spend,
                "spend_reset_window": None,
                "budget_override_id": override_id,
                "budget_override": None if override_id is None else {"budget_duration": "1d"},
                "budget_override_expires_at": override_expires_at,
            }
            for member_id, (budget_id, spend, override_id, override_expires_at) in (members or {}).items()
        }
        self.fail_commit: int | None = None
        self.commits = 0
        self.advances = 0
        self.stale_due_budgets: list[types.SimpleNamespace] | None = None
        replica: Final = [types.SimpleNamespace(**vars(budget)) for budget in self.budgets.values()]

        async def find_stored_budget(*, where: Mapping[str, str]) -> types.SimpleNamespace | None:
            return next((budget for budget in replica if budget.budget_id == where["budget_id"]), None)

        self.client = types.SimpleNamespace(
            tx=self._transaction,
            writer_db=types.SimpleNamespace(
                litellm_budgettable=types.SimpleNamespace(
                    find_many=self._find_budgets,
                    find_unique=lambda where: _async_value(self.budgets.get(where["budget_id"])),
                    update=self._write_budget,
                ),
                tx=self._transaction,
                query_raw=AsyncMock(return_value=[]),
            ),
            db=types.SimpleNamespace(
                litellm_budgettable=types.SimpleNamespace(
                    find_unique=find_stored_budget,
                    find_many=lambda where: _async_value(
                        [budget for budget in replica if _row_matches(vars(budget), where)]
                    ),
                    update=self._write_budget,
                ),
                litellm_endusertable=self,
                litellm_teammembership=MockTable(),
                litellm_verificationtoken=MockTable(),
                litellm_organizationtable=MockTable(),
                litellm_tagtable=MockTable(),
                litellm_modelaccessgroupbudgettable=MockTable(),
                litellm_projecttable=MockTable(),
                litellm_customerorganizationtable=MockTable(),
                litellm_customerteamtable=MockTable(),
                litellm_customermembertable=types.SimpleNamespace(find_many=self._find_members),
                batch_=self._batch,
                query_raw=lambda _query, _budget_ids: _async_value([]),
            ),
            get_data=self._due_budgets,
        )

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[types.SimpleNamespace]:
        yield self.client.writer_db

    def spend(self) -> dict[str, _Cell]:
        return {user_id: row["spend"] for user_id, row in self.rows.items()}

    def org_spend(self) -> dict[str, _Cell]:
        return {org_id: row["spend"] for org_id, row in self.orgs.items()}

    def member_spend(self) -> dict[str, _Cell]:
        return {member_id: row["spend"] for member_id, row in self.members.items()}

    def window_ends(self) -> dict[str, datetime | None]:
        return {budget_id: budget.budget_reset_at for budget_id, budget in self.budgets.items()}

    def add_spend(self, user_id: str, amount: float) -> None:
        self.rows[user_id]["spend"] = cast(float, self.rows[user_id]["spend"]) + amount

    async def _due_budgets(self, table_name: str, query_type: str, reset_at: datetime, limit: int):
        if self.stale_due_budgets is not None:
            return self.stale_due_budgets
        return [
            types.SimpleNamespace(**vars(budget))
            for budget in self.budgets.values()
            if budget.budget_reset_at is None or budget.budget_reset_at < reset_at
        ]

    async def _find_budgets(self, where: dict[str, object]):
        return [
            types.SimpleNamespace(**vars(budget))
            for budget in self.budgets.values()
            if _row_matches(vars(budget), where)
        ]

    async def _write_budget(self, where: dict[str, object], data: dict[str, object]):
        budget = self.budgets[cast(str, where["budget_id"])]
        vars(budget).update({**data, "updated_at": next(self._write_times)})
        return types.SimpleNamespace(**vars(budget))

    async def find_many(self, where: dict[str, object], order: dict[str, str], take: int):
        matching = sorted(
            (row for row in self.rows.values() if _row_matches(row, where)), key=lambda row: str(row["user_id"])
        )
        return [types.SimpleNamespace(**row) for row in matching[:take]]

    async def _find_members(
        self,
        where: dict[str, object],
        include: dict[str, bool] | None = None,
        order: dict[str, str] | None = None,
        take: int | None = None,
    ):
        matching = sorted(
            (row for row in self.members.values() if _row_matches(row, where)),
            key=lambda row: str(row["customer_member_id"]),
        )
        return [self._member_with_budgets(row) for row in matching[:take]]

    def _member_with_budgets(self, row: dict[str, _Cell]) -> types.SimpleNamespace:
        override_id: Final = row["budget_override_id"]
        return types.SimpleNamespace(
            **{
                **row,
                "budget": types.SimpleNamespace(**vars(self.budgets[cast(str, row["budget_id"])])),
                "budget_override": (
                    None if override_id is None else types.SimpleNamespace(**vars(self.budgets[cast(str, override_id)]))
                ),
            }
        )

    def _batch(self) -> MockBatcher:
        batcher = MockBatcher()

        async def _commit():
            self.commits += 1
            if self.commits == self.fail_commit:
                raise RuntimeError("lock timeout")
            commit_time = next(self._write_times)
            for call in batcher.calls:
                self._apply(call, commit_time)
            batcher.committed = True

        batcher.commit = _commit
        return batcher

    def _apply(self, call: dict[str, Any], commit_time: datetime) -> None:
        if call["table"] == "budget":
            budget = self.budgets[call["where"]["budget_id"]]
            budget.budget_reset_at = call["data"]["budget_reset_at"]
            budget.budget_reset_count += call["data"]["budget_reset_count"]["increment"]
            budget.updated_at = commit_time
            self.advances += 1
            return
        rows = {"enduser": self.rows, "org": self.orgs, "customer_member": self.members}.get(call["table"])
        if rows is None:
            return
        for row in rows.values():
            if not _row_matches(row, call["where"]):
                continue
            for column, value in call["data"].items():
                row[column] = row[column] - value["decrement"] if isinstance(value, dict) else value


_OTHER_TIER_WINDOW: Final = _CLOSED_WINDOW - timedelta(hours=6)


@pytest.mark.parametrize("capped_window", [_CLOSED_WINDOW, None], ids=["reset-time-set", "no-reset-time"])
@pytest.mark.parametrize(
    "failing_commit, spend_after_failure",
    [
        (3, {"capless": 0, "double-cap": 15.0, "over-cap": 5.0, "under-cap": 0}),
        (2, {"capless": 0, "double-cap": 15.0, "over-cap": 15.0, "under-cap": 8.0}),
    ],
    ids=["window-advance-fails", "second-page-fails"],
)
def test_retried_budget_reset_never_resets_an_end_user_twice_in_one_window(
    rollover_enabled, ticking_reset_clock, monkeypatch, failing_commit, spend_after_failure, capped_window
):
    """#50898: end-user pages commit before the window advance. When a later
    commit fails the tier stays due, and the retry must leave the rows an
    earlier page already reset alone: re-running the cap predicate would
    zero the carried overage, and re-zeroing would refund spend accrued since."""
    _make_counter_invalidation_job(monkeypatch)
    monkeypatch.setattr(reset_budget_job_module, "RESET_BUDGET_JOB_BATCH_SIZE", 2)
    ledger: Final = _EndUserLedger(
        budgets={"capped": (10.0, capped_window), "uncapped": (None, _OTHER_TIER_WINDOW)},
        endusers={
            "capless": ("uncapped", 4.0, None),
            "double-cap": ("capped", 25.0, None),
            "over-cap": ("capped", 15.0, None),
            "under-cap": ("capped", 8.0, None),
        },
    )
    ledger.fail_commit = failing_commit
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)

    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.advances == 0, "the failed tick must leave both tiers due"
    assert ledger.spend() == spend_after_failure

    ledger.add_spend("capless", 3.0)
    ledger.add_spend("double-cap", 3.0)
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert all(window_end > _CLOSED_WINDOW for window_end in ledger.window_ends().values()), ledger.window_ends()
    assert ledger.spend() == {"capless": 3.0, "double-cap": 18.0, "over-cap": 5.0, "under-cap": 0}


def test_an_end_user_moved_to_another_tier_is_reset_when_that_tier_s_window_closes(
    rollover_enabled, ticking_reset_clock, monkeypatch
):
    """A daily and a weekly tier that close in one sweep have closed as many
    windows each. An end user the daily tier reset once more before moving to
    the weekly tier must still be reset when the weekly window closes."""
    _make_counter_invalidation_job(monkeypatch)
    ledger: Final = _EndUserLedger(
        budgets={"daily": (10.0, _CLOSED_WINDOW), "weekly": (10.0, _CLOSED_WINDOW)},
        endusers={"moved": ("daily", 15.0, None), "stayed": ("weekly", 15.0, None)},
    )
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    ledger.add_spend("moved", 17.0)
    ledger.budgets["daily"].budget_reset_at = _CLOSED_WINDOW + timedelta(days=1)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.spend() == {"moved": 12.0, "stayed": 5.0}

    ledger.rows["moved"]["budget_id"] = "weekly"
    ledger.add_spend("stayed", 17.0)
    ledger.budgets["weekly"].budget_reset_at = _CLOSED_WINDOW + timedelta(days=7)
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.spend() == {"moved": 2.0, "stayed": 12.0}


@pytest.mark.parametrize(
    "first_window, next_window",
    [
        (_CLOSED_WINDOW, _CLOSED_WINDOW + timedelta(days=1)),
        (None, None),
        (_CLOSED_WINDOW, None),
    ],
    ids=["next-window-closes", "tier-never-reset", "reset-time-cleared-by-an-admin"],
)
def test_end_users_are_reset_again_when_the_next_window_closes(
    rollover_enabled, ticking_reset_clock, monkeypatch, first_window, next_window
):
    _make_counter_invalidation_job(monkeypatch)
    ledger: Final = _EndUserLedger(
        budgets={"capped": (10.0, first_window)}, endusers={"over-cap": ("capped", 15.0, None)}
    )
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.spend() == {"over-cap": 5.0}

    ledger.add_spend("over-cap", 17.0)
    ledger.budgets["capped"].budget_reset_at = next_window
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.spend() == {"over-cap": 12.0}


async def _post_budget_update(
    monkeypatch: pytest.MonkeyPatch, ledger: _EndUserLedger, request: BudgetNewRequest
) -> None:
    proxy_server: Final = sys.modules["litellm.proxy.proxy_server"]
    monkeypatch.setattr(proxy_server, "prisma_client", ledger.client, raising=False)
    monkeypatch.setattr(proxy_server, "litellm_proxy_admin_name", "admin", raising=False)
    await update_budget(request, user_api_key_dict=UserAPIKeyAuth(user_id="admin"))


def test_a_reset_forced_back_to_the_window_just_closed_resets_its_end_users_again(
    rollover_enabled, ticking_reset_clock, monkeypatch
):
    """An admin forces a reset by writing the time the window last closed
    through /budget/update. The end users that window already reset must reset
    again with the tier's orgs, not keep their spend behind its stamp."""
    _make_counter_invalidation_job(monkeypatch)
    ledger: Final = _EndUserLedger(
        budgets={"capped": (10.0, _CLOSED_WINDOW)},
        endusers={"over-cap": ("capped", 15.0, None)},
        orgs={"org-over-cap": ("capped", 15.0)},
    )
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    ledger.add_spend("over-cap", 17.0)
    ledger.orgs["org-over-cap"]["spend"] = 22.0

    asyncio.run(
        _post_budget_update(monkeypatch, ledger, BudgetNewRequest(budget_id="capped", budget_reset_at=_CLOSED_WINDOW))
    )
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.org_spend() == {"org-over-cap": 12.0}
    assert ledger.spend() == {"over-cap": 12.0}


def test_a_reset_forced_on_the_default_end_user_tier_resets_end_users_without_a_tier(
    rollover_enabled, ticking_reset_clock, monkeypatch
):
    """End users with no tier of their own ride litellm.max_end_user_budget_id.
    An admin forcing that tier's reset must reset them again too."""
    _make_counter_invalidation_job(monkeypatch)
    monkeypatch.setattr("litellm.max_end_user_budget_id", "default-tier")
    ledger: Final = _EndUserLedger(
        budgets={"default-tier": (10.0, _CLOSED_WINDOW)}, endusers={"unlinked": (None, 15.0, None)}
    )
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.spend() == {"unlinked": 5.0}
    ledger.add_spend("unlinked", 17.0)

    asyncio.run(
        _post_budget_update(monkeypatch, ledger, BudgetNewRequest(budget_id="default-tier", budget_reset_at=_CLOSED_WINDOW))
    )
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.spend() == {"unlinked": 12.0}


def test_an_unrelated_tier_edit_while_its_window_advance_fails_does_not_reset_end_users_again(
    rollover_enabled, ticking_reset_clock, monkeypatch
):
    """An admin can change a tier's rate limit while its window advance keeps
    failing. The retry must still leave the end users already reset alone."""
    _make_counter_invalidation_job(monkeypatch)
    ledger: Final = _EndUserLedger(
        budgets={"capped": (10.0, _CLOSED_WINDOW)}, endusers={"over-cap": ("capped", 15.0, None)}
    )
    ledger.fail_commit = 2
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.advances == 0, "the failed tick must leave the tier due"
    assert ledger.spend() == {"over-cap": 5.0}

    asyncio.run(_post_budget_update(monkeypatch, ledger, BudgetNewRequest(budget_id="capped", rpm_limit=100)))
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.advances == 1
    assert ledger.spend() == {"over-cap": 5.0}


_FUTURE_WINDOW: Final = _CLOSED_WINDOW + timedelta(days=400)


@pytest.mark.parametrize(
    "budgets, override_id, override_expires_at",
    [
        ({"template": (10.0, _CLOSED_WINDOW)}, None, None),
        ({"template": (10.0, _FUTURE_WINDOW), "override": (10.0, _CLOSED_WINDOW)}, "override", None),
        ({"template": (10.0, _CLOSED_WINDOW), "override": (10.0, _FUTURE_WINDOW)}, "override", _CLOSED_WINDOW),
    ],
    ids=["template-clock", "override-clock", "expired-override"],
)
def test_retried_budget_reset_never_resets_a_customer_member_twice_in_one_window(
    rollover_enabled, ticking_reset_clock, monkeypatch, budgets, override_id, override_expires_at
):
    """Customer member pages commit before the window advance, like end-user
    pages. When the advance fails, the retry must leave the member a page
    already reset alone, whether its template or an unexpired override with
    its own duration owns the reset clock."""
    _make_counter_invalidation_job(monkeypatch)
    ledger: Final = _EndUserLedger(
        budgets=budgets, endusers={}, members={"member": ("template", 25.0, override_id, override_expires_at)}
    )
    ledger.fail_commit = 2
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.advances == 0, "the failed tick must leave the tier due"
    assert ledger.member_spend() == {"member": 15.0}

    ledger.members["member"]["spend"] = 18.0
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.advances == 1
    assert ledger.member_spend() == {"member": 18.0}


def test_a_tier_duration_changed_while_its_window_advance_fails_resets_end_users_when_the_new_window_closes(
    rollover_enabled, ticking_reset_clock, monkeypatch
):
    """Changing a tier's duration through /budget/update moves its reset time
    without closing a window. An end user the failed attempt already reset
    must still be reset when that moved window closes."""
    _make_counter_invalidation_job(monkeypatch)
    ledger: Final = _EndUserLedger(
        budgets={"capped": (10.0, _CLOSED_WINDOW)}, endusers={"over-cap": ("capped", 15.0, None)}
    )
    ledger.fail_commit = 2
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.advances == 0, "the failed tick must leave the tier due"
    assert ledger.spend() == {"over-cap": 5.0}

    asyncio.run(_post_budget_update(monkeypatch, ledger, BudgetNewRequest(budget_id="capped", budget_duration="7d")))
    ledger.add_spend("over-cap", 17.0)
    ticking_reset_clock.skipped = timedelta(days=10)
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.advances == 1
    assert ledger.spend() == {"over-cap": 12.0}


def test_a_tier_recreated_under_the_same_id_resets_end_users_its_old_window_reset(
    rollover_enabled, ticking_reset_clock, monkeypatch
):
    """End users without a tier ride litellm.max_end_user_budget_id. When that
    tier is deleted and recreated with the reset time the old one had, its
    first window must still reset the end users the old tier reset."""
    _make_counter_invalidation_job(monkeypatch)
    monkeypatch.setattr("litellm.max_end_user_budget_id", "default-tier")
    ledger: Final = _EndUserLedger(
        budgets={"default-tier": (10.0, _CLOSED_WINDOW)}, endusers={"unlinked": (None, 15.0, None)}
    )
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.spend() == {"unlinked": 5.0}

    vars(ledger.budgets["default-tier"]).update(
        budget_reset_at=_CLOSED_WINDOW, budget_reset_count=0, created_at=_UNEDITED_TIER + timedelta(days=60)
    )
    ledger.add_spend("unlinked", 17.0)
    asyncio.run(job.reset_budget_for_litellm_budget_table())

    assert ledger.spend() == {"unlinked": 12.0}


@pytest.mark.parametrize("first_window", [_CLOSED_WINDOW, None], ids=["reset-time-set", "no-reset-time"])
def test_a_sweep_that_read_the_tiers_before_another_sweep_advanced_one_leaves_that_tier_alone(
    rollover_enabled, ticking_reset_clock, monkeypatch, first_window
):
    """Without a pod lock every pod sweeps, and a read replica can lag the
    writer. A pod whose read came before another pod advanced a tier must not
    reset that tier's end users or orgs again, even while it still sweeps
    another tier, nor stamp them in a way that skips the next window."""
    _make_counter_invalidation_job(monkeypatch)
    ledger: Final = _EndUserLedger(
        budgets={"other-tier": (10.0, _OTHER_TIER_WINDOW), "capped": (10.0, first_window)},
        endusers={"over-cap": ("capped", 15.0, None)},
        orgs={"org-over-cap": ("capped", 15.0), "other-org": ("other-tier", 15.0)},
    )
    read_before_the_advance: Final = [types.SimpleNamespace(**vars(budget)) for budget in ledger.budgets.values()]
    job: Final = ResetBudgetJob(proxy_logging_obj=MockProxyLogging(), prisma_client=ledger.client)
    ledger.stale_due_budgets = [read_before_the_advance[1]]
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    next_window: Final = ledger.budgets["capped"].budget_reset_at
    assert ledger.org_spend() == {"org-over-cap": 5.0, "other-org": 15.0}

    ledger.stale_due_budgets = read_before_the_advance
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.spend() == {"over-cap": 5.0}
    assert ledger.org_spend() == {"org-over-cap": 5.0, "other-org": 5.0}
    assert ledger.budgets["capped"].budget_reset_at == next_window

    ledger.add_spend("over-cap", 17.0)
    ledger.budgets["capped"].budget_reset_at = _CLOSED_WINDOW + timedelta(days=1)
    ledger.stale_due_budgets = None
    asyncio.run(job.reset_budget_for_litellm_budget_table())
    assert ledger.spend() == {"over-cap": 12.0}


def test_budget_cascade_zeroes_everything_when_rollover_disabled(reset_budget_job, mock_prisma_client, monkeypatch):
    """Control: with the flag off the cascade keeps the plain zeroing writes."""
    _make_counter_invalidation_job(monkeypatch)
    budget = _budget_row(budget_id="budget-off", budget_duration="7d", max_budget=10.0)
    mock_prisma_client.data["budget"] = [budget]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    membership_writes = _batch_writes(mock_prisma_client, "team_membership")
    assert membership_writes == [
        {
            "table": "team_membership",
            "op": "update_many",
            "where": {"budget_id": {"in": ["budget-off"]}},
            "data": {"spend": 0, "budget_period_start": budget.budget_reset_at},
        }
    ]


def test_window_reset_carries_counter_overage_when_rollover_enabled(rollover_enabled, monkeypatch):
    """A per-window counter at 130 against a 100 cap restarts the window at 30."""
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=5)).isoformat() + "Z"
    key_rows = [
        {
            "token": "sk-roll",
            "budget_limits": [{"budget_duration": "1d", "reset_at": expired, "max_budget": 100.0}],
        }
    ]
    job, prisma_client, spend_counter_cache = _make_reset_budget_windows_job(
        monkeypatch, key_rows=key_rows, team_rows=[]
    )
    spend_counter_cache.memory["spend:key:sk-roll:window:1d"] = 130.0

    asyncio.run(job.reset_budget_windows())

    assert len(_window_cas_writes(prisma_client)) == 1
    assert spend_counter_cache.memory["spend:key:sk-roll:window:1d"] == 30.0


def test_window_reset_zeroes_counter_when_rollover_disabled(monkeypatch):
    now = datetime.utcnow()
    expired = (now - timedelta(minutes=5)).isoformat() + "Z"
    key_rows = [
        {
            "token": "sk-off",
            "budget_limits": [{"budget_duration": "1d", "reset_at": expired, "max_budget": 100.0}],
        }
    ]
    job, prisma_client, spend_counter_cache = _make_reset_budget_windows_job(
        monkeypatch, key_rows=key_rows, team_rows=[]
    )
    spend_counter_cache.memory["spend:key:sk-off:window:1d"] = 130.0

    asyncio.run(job.reset_budget_windows())

    assert spend_counter_cache.memory["spend:key:sk-off:window:1d"] == 0.0


def _apply_spend_payload(db_spend: float, spend_field: dict[str, float]) -> float:
    return db_spend - spend_field["decrement"]


_RACE_TABLES = [
    (
        lambda job: job.reset_budget_for_litellm_keys(),
        "key",
        "token",
        "tok-race",
        lambda now: type(
            "Key",
            (),
            {"spend": 5.0, "budget_duration": "1d", "budget_reset_at": now, "token": "tok-race"},
        ),
    ),
    (
        lambda job: job.reset_budget_for_litellm_users(),
        "user",
        "user_id",
        "user-race",
        lambda now: type(
            "User",
            (),
            {"spend": 5.0, "budget_duration": "7d", "budget_reset_at": now, "user_id": "user-race"},
        ),
    ),
    (
        lambda job: job.reset_budget_for_litellm_teams(),
        "team",
        "team_id",
        "team-race",
        lambda now: type(
            "Team",
            (),
            {"spend": 5.0, "budget_duration": "1mo", "budget_reset_at": now, "team_id": "team-race"},
        ),
    ),
]


@pytest.mark.parametrize("run_phase, table, id_field, id_value, row_factory", _RACE_TABLES)
def test_reset_decrement_preserves_spend_landed_after_read(
    reset_budget_job, mock_prisma_client, run_phase, table, id_field, id_value, row_factory
):
    """LIT-7814: spend flushed between the read and the commit survives the reset."""
    now = datetime.now(timezone.utc)
    mock_prisma_client.data[table] = [row_factory(now)]

    asyncio.run(run_phase(reset_budget_job))

    writes = _batch_writes(mock_prisma_client, table)
    assert len(writes) == 1
    assert writes[0]["where"] == {id_field: id_value, "budget_reset_at": now}
    assert writes[0]["data"]["spend"] == {"decrement": 5.0}
    assert writes[0]["data"]["budget_reset_at"] > now
    assert _apply_spend_payload(db_spend=5.4, spend_field=writes[0]["data"]["spend"]) == pytest.approx(0.4)


@pytest.mark.parametrize("run_phase, table, id_field, id_value, row_factory", _RACE_TABLES)
def test_reset_decrement_subsumes_rollover_cap(
    rollover_enabled, reset_budget_job, mock_prisma_client, run_phase, table, id_field, id_value, row_factory
):
    """Rollover on, spend over the cap decrements by the cap itself."""
    now = datetime.now(timezone.utc)
    row = row_factory(now)
    row.max_budget = 3.0
    mock_prisma_client.data[table] = [row]

    asyncio.run(run_phase(reset_budget_job))

    writes = _batch_writes(mock_prisma_client, table)
    assert len(writes) == 1
    assert writes[0]["data"]["spend"] == {"decrement": 3.0}
    assert _apply_spend_payload(db_spend=5.4, spend_field=writes[0]["data"]["spend"]) == pytest.approx(2.4)


@pytest.mark.parametrize("run_phase, table, id_field, id_value, row_factory", _RACE_TABLES)
def test_reset_decrement_under_cap_with_rollover(
    rollover_enabled, reset_budget_job, mock_prisma_client, run_phase, table, id_field, id_value, row_factory
):
    """Rollover on, spend under the cap decrements by the read-time spend."""
    now = datetime.now(timezone.utc)
    row = row_factory(now)
    row.spend = 2.0
    row.max_budget = 3.0
    mock_prisma_client.data[table] = [row]

    asyncio.run(run_phase(reset_budget_job))

    writes = _batch_writes(mock_prisma_client, table)
    assert len(writes) == 1
    assert writes[0]["data"]["spend"] == {"decrement": 2.0}
    assert _apply_spend_payload(db_spend=2.4, spend_field=writes[0]["data"]["spend"]) == pytest.approx(0.4)


@pytest.mark.parametrize("run_phase, table, id_field, id_value, row_factory", _RACE_TABLES)
def test_reset_zero_spend_row_writes_noop_decrement(
    reset_budget_job, mock_prisma_client, run_phase, table, id_field, id_value, row_factory
):
    """A spend=0 row gets a no-op decrement, never an absolute spend=0."""
    now = datetime.now(timezone.utc)
    row = row_factory(now)
    row.spend = 0.0
    mock_prisma_client.data[table] = [row]

    asyncio.run(run_phase(reset_budget_job))

    writes = _batch_writes(mock_prisma_client, table)
    assert len(writes) == 1
    assert writes[0]["data"]["spend"] == {"decrement": 0.0}
    assert writes[0]["data"]["budget_reset_at"] > now
    assert _apply_spend_payload(db_spend=0.4, spend_field=writes[0]["data"]["spend"]) == pytest.approx(0.4)


def test_reset_deletes_spend_counter_instead_of_seeding(reset_budget_job, mock_prisma_client, monkeypatch):
    """A reset deletes the counter so the next read reseeds from the committed row."""
    counter_cache = _make_counter_invalidation_job(monkeypatch)
    now = datetime.now(timezone.utc)
    mock_prisma_client.data["user"] = [
        type(
            "User",
            (),
            {"spend": 5.0, "budget_duration": "7d", "budget_reset_at": now, "id": "user-r", "user_id": "carol"},
        )
    ]

    asyncio.run(reset_budget_job.reset_budget_for_litellm_users())

    assert "spend:user:carol" in counter_cache.deleted()
    assert counter_cache.memory == {}
    assert [command for command in counter_cache.commands if command.startswith("SET ")] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("source", tuple(source for source in _WINDOW_SOURCES if source.counters), ids=("user", "key", "team"))
async def test_a_budget_window_write_renders_a_postgres_update_span_for_its_table(
    postgres_span_names: Callable[[], Awaitable[tuple[str, ...]]],
    source: _WindowSource,
    frozen_reset_clock: datetime,
) -> None:
    client: Final = _window_prisma_client()
    client.db.execute_raw = engine_call(return_value=1)
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client)

    await job._reset_window_row(
        source, "row-1", ({"budget_duration": "1h", "reset_at": "2024-06-15T09:00:00Z"},),
        frozen_reset_clock, FakeSpendCounters(redis=None).store(),
    )

    assert await postgres_span_names() == (
        f"postgres.update {source.table}",
        "postgres.update LiteLLM_BudgetWindowSpend",
    )


def _attrify(d: dict):
    """
    Wrap a dict so that attribute access (`.token`, `.user_id`, `.team_id`,
    etc.) works alongside the existing item-access the fake_reset_* helpers
    rely on. The reset job's narrow-write helpers use `getattr(item, "token",
    None)` (et al), which returns None for plain dicts — that would silently
    skip the row.
    """

    class _AttrDict(dict):
        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError:
                raise AttributeError(k)

        def __setattr__(self, k, v):
            self[k] = v

    return _AttrDict({"budget_reset_at": None, **d})


def _wire_batcher_for_test(prisma_client, fail_commit=False):
    """
    Wire prisma_client.db.batch_() to return a mock batcher whose .commit() is
    awaitable and whose per-table .update()/.update_many() calls get captured.
    The reset job writes every reset through prisma.db.batch_() — key/user/team
    rows one by one, and the budget tier's cascade as a single transaction — so
    tests must let that batch path complete.

    Only committed batches contribute to the returned list, mirroring prisma:
    with fail_commit=True the transaction blows up and must persist nothing.

    Returns the list that will accumulate {table, op, where, data} dicts from
    each captured write.
    """
    batch_calls = []

    def make_batcher():
        queued = []

        class _Table:
            def __init__(self, table_name):
                self._table_name = table_name

            def update(self, where=None, data=None):
                queued.append(
                    {
                        "table": self._table_name,
                        "op": "update",
                        "where": where,
                        "data": data,
                    }
                )

            def update_many(self, where=None, data=None):
                queued.append(
                    {
                        "table": self._table_name,
                        "op": "update_many",
                        "where": where,
                        "data": data,
                    }
                )

        async def commit():
            if fail_commit:
                raise RuntimeError("simulated Postgres failure committing the batch")
            batch_calls.extend(queued)

        batcher = MagicMock()
        batcher.litellm_verificationtoken = _Table("key")
        batcher.litellm_usertable = _Table("user")
        batcher.litellm_teamtable = _Table("team")
        batcher.litellm_budgettable = _Table("budget")
        batcher.litellm_teammembership = _Table("team_membership")
        batcher.litellm_organizationtable = _Table("org")
        batcher.litellm_tagtable = _Table("tag")
        batcher.litellm_endusertable = _Table("enduser")

        def execute_raw(query: str, *args: object) -> None:
            write: Final = _raw_reset_write(query, args)
            if write is not None:
                queued.append(write)

        batcher.execute_raw = execute_raw
        batcher.commit = commit
        return batcher

    prisma_client.db.batch_ = MagicMock(side_effect=make_batcher)
    return batch_calls


def _wire_cascade_reads_for_test(prisma_client, endusers=()):
    """
    The budget tier's cascade reads the rows it is about to zero, so their
    spend counters can be invalidated after the commit. Give each of those
    tables an awaitable find_many so the reads resolve instead of falling into
    the job's warn-and-continue path.

    End users are read by the paged reset and the post-commit invalidation
    walk rather than by ``get_data``, so callers that care about them pass
    them here. Every tier stays due on the writer's budget table.
    """
    for table in (
        "litellm_teammembership",
        "litellm_verificationtoken",
        "litellm_organizationtable",
        "litellm_tagtable",
        "litellm_customerteamtable",
        "litellm_customermembertable",
    ):
        getattr(prisma_client.db, table).find_many = AsyncMock(return_value=[])
    prisma_client.writer_db.litellm_budgettable = _DueTierTable()
    prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=list(endusers))


@pytest.mark.asyncio
async def test_reset_budget_keys_partial_failure():
    """
    Test that if one key fails to reset, the failure for that key does not block processing of the other keys.
    We simulate two keys where the first fails and the second succeeds.
    """
    # Arrange
    key1 = {
        "id": "key1",
        "spend": 10.0,
        "budget_duration": 60,
    }  # Will trigger simulated failure
    key2 = {"id": "key2", "spend": 15.0, "budget_duration": 60}  # Should be updated
    key3 = {"id": "key3", "spend": 20.0, "budget_duration": 60}  # Should be updated
    key4 = {"id": "key4", "spend": 25.0, "budget_duration": 60}  # Should be updated
    key5 = {"id": "key5", "spend": 30.0, "budget_duration": 60}  # Should be updated
    key6 = {"id": "key6", "spend": 35.0, "budget_duration": 60}  # Should be updated

    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=[key1, key2, key3, key4, key5, key6])
    prisma_client.update_data = AsyncMock()
    # Reset job writes key resets via prisma.db.batch_().<table>.update — not
    # via update_data — so wire that path.
    batch_calls = _wire_batcher_for_test(prisma_client)

    # Using a dummy logging object with async hooks mocked out.
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    now = datetime.utcnow()

    # token is needed because the new write path uses where={"token": ...}
    # and _AttrDict makes getattr work alongside item access used by fake_reset_key.
    for k in [key1, key2, key3, key4, key5, key6]:
        k.setdefault("token", k["id"])
    key1, key2, key3, key4, key5, key6 = (_attrify(k) for k in [key1, key2, key3, key4, key5, key6])
    pre_reset_spend = {k["token"]: k["spend"] for k in [key2, key3, key4, key5, key6]}
    prisma_client.get_data = AsyncMock(return_value=[key1, key2, key3, key4, key5, key6])

    async def fake_reset_key(key, current_time, reset_settings=None):
        if key["id"] == "key1":
            # Simulate a failure on key1 (for example, this might be due to an invariant check)
            raise Exception("Simulated failure for key1")
        else:
            # Simulate successful reset modification
            key["spend"] = 0.0
            # Compute a new reset time based on the budget duration
            key["budget_reset_at"] = current_time + timedelta(seconds=key["budget_duration"])
            return key

    with patch.object(ResetBudgetJob, "_reset_budget_for_key", side_effect=fake_reset_key) as mock_reset_key:
        # Call the method; even though one key fails, the loop should process both
        await job.reset_budget_for_litellm_keys()
        # Allow any created tasks (logging hooks) to schedule
        await asyncio.sleep(0.1)

    # Assert that the helper was called for 6 keys
    assert mock_reset_key.call_count == 6

    # Assert that the new narrow write path got 5 batched updates (key1 failed).
    # update_data must NOT have been called for keys.
    prisma_client.update_data.assert_not_awaited()
    key_writes = [c for c in batch_calls if c["table"] == "key"]
    assert len(key_writes) == 5
    written_ids = [c["where"]["token"] for c in key_writes]
    assert written_ids == ["key2", "key3", "key4", "key5", "key6"]
    # And every write must carry only {spend, budget_reset_at} — never the full row.
    for c in key_writes:
        assert set(c["data"].keys()) == {"spend", "budget_reset_at"}
        assert c["data"]["spend"] == {"decrement": pre_reset_spend[c["where"]["token"]]}

    # Verify that the failure logging hook was scheduled (due to the failure for key1)
    failure_hook_calls = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args_list
    # There should be one failure hook call for keys (with call_type "reset_budget_keys")
    assert any(call.kwargs.get("call_type") == "reset_budget_keys" for call in failure_hook_calls)


@pytest.mark.asyncio
async def test_reset_budget_users_partial_failure():
    """
    Test that if one user fails to reset, the reset loop still processes the other users.
    We simulate two users where the first fails and the second is updated.
    """
    user1 = {
        "id": "user1",
        "spend": 20.0,
        "budget_duration": 120,
    }  # Will trigger simulated failure
    user2 = {"id": "user2", "spend": 25.0, "budget_duration": 120}  # Should be updated
    user3 = {"id": "user3", "spend": 30.0, "budget_duration": 120}  # Should be updated
    user4 = {"id": "user4", "spend": 35.0, "budget_duration": 120}  # Should be updated
    user5 = {"id": "user5", "spend": 40.0, "budget_duration": 120}  # Should be updated
    user6 = {"id": "user6", "spend": 45.0, "budget_duration": 120}  # Should be updated

    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=[user1, user2, user3, user4, user5, user6])
    prisma_client.update_data = AsyncMock()
    batch_calls = _wire_batcher_for_test(prisma_client)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    # user_id required for the new write path's where clause; _AttrDict so
    # getattr(u, 'user_id') works alongside the dict access fake_reset_user uses.
    for u in [user1, user2, user3, user4, user5, user6]:
        u.setdefault("user_id", u["id"])
    user1, user2, user3, user4, user5, user6 = (_attrify(u) for u in [user1, user2, user3, user4, user5, user6])
    pre_reset_spend = {u["user_id"]: u["spend"] for u in [user2, user3, user4, user5, user6]}
    prisma_client.get_data = AsyncMock(return_value=[user1, user2, user3, user4, user5, user6])

    async def fake_reset_user(user, current_time, reset_settings=None):
        if user["id"] == "user1":
            raise Exception("Simulated failure for user1")
        else:
            user["spend"] = 0.0
            user["budget_reset_at"] = current_time + timedelta(seconds=user["budget_duration"])
            return user

    with patch.object(ResetBudgetJob, "_reset_budget_for_user", side_effect=fake_reset_user) as mock_reset_user:
        await job.reset_budget_for_litellm_users()
        await asyncio.sleep(0.1)

    assert mock_reset_user.call_count == 6
    prisma_client.update_data.assert_not_awaited()
    user_writes = [c for c in batch_calls if c["table"] == "user"]
    assert len(user_writes) == 5
    written_ids = [c["where"]["user_id"] for c in user_writes]
    assert written_ids == ["user2", "user3", "user4", "user5", "user6"]
    for c in user_writes:
        assert set(c["data"].keys()) == {"spend", "budget_reset_at"}
        assert c["data"]["spend"] == {"decrement": pre_reset_spend[c["where"]["user_id"]]}

    failure_hook_calls = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args_list
    assert any(call.kwargs.get("call_type") == "reset_budget_users" for call in failure_hook_calls)


@pytest.mark.asyncio
async def test_reset_budget_endusers_cascade_failure_is_all_or_nothing():
    """
    A failure anywhere in the budget-tier cascade must persist nothing, so the
    tier stays due and the next scheduler tick retries it. Before the fix the
    job committed the new budget_reset_at first and zeroed the dependent spend
    afterwards, so a failure here left the tier stamped for the next window
    while every end user stayed at the cap.
    """
    endusers = [_attrify({"user_id": f"user{i}", "spend": 20.0 + i, "budget_id": "budget1"}) for i in range(1, 7)]

    budget1 = LiteLLM_BudgetTableFull(
        **{
            "budget_id": "budget1",
            "max_budget": 65.0,
            "budget_duration": "2d",
            "created_at": datetime.now(timezone.utc) - timedelta(days=3),
        }
    )

    prisma_client = MagicMock()

    async def get_data_mock(table_name, *args, **kwargs):
        if table_name == "budget":
            return [budget1]
        elif table_name == "enduser":
            return endusers
        return []

    prisma_client.get_data = AsyncMock()
    prisma_client.get_data.side_effect = get_data_mock
    prisma_client.update_data = AsyncMock()
    batch_calls = _wire_batcher_for_test(prisma_client, fail_commit=True)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    await job.reset_budget_for_litellm_budget_table()
    await asyncio.sleep(0.1)

    assert batch_calls == [], "a failed cascade must not persist any write"
    assert prisma_client.update_data.await_count == 0, (
        "budget_reset_at must not be advanced outside the cascade transaction"
    )

    failure_hook_calls = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args_list
    assert any(call.kwargs.get("call_type") == "reset_budget_endusers" for call in failure_hook_calls)
    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_not_called()


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return _FROZEN_NOW if tz is None else _FROZEN_NOW.astimezone(tz)

    @classmethod
    def utcnow(cls):
        return _FROZEN_NOW.replace(tzinfo=None)


_FROZEN_NOW: Final = _FrozenClock(2024, 6, 15, 10, 30, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def frozen_reset_clock(monkeypatch: pytest.MonkeyPatch) -> datetime:
    from litellm.proxy.common_utils import timezone_utils

    monkeypatch.setattr(reset_budget_job_module, "datetime", _FrozenClock)
    monkeypatch.setattr(timezone_utils, "datetime", _FrozenClock)
    monkeypatch.setattr(sys.modules[__name__], "datetime", _FrozenClock)
    return _FROZEN_NOW


async def _await_tasks_spawned_by(operation: Awaitable[None]) -> None:
    already_running: Final = asyncio.all_tasks()
    await operation
    await asyncio.gather(*(asyncio.all_tasks() - already_running - {asyncio.current_task()}))


@pytest.mark.asyncio
async def test_reset_budget_endusers_are_zeroed_with_the_budget_window_advance(frozen_reset_clock):
    endusers: Final = [
        _attrify({"user_id": f"user{i}", "spend": 20.0 + i, "budget_id": "budget1"}) for i in range(1, 7)
    ]

    budget1: Final = LiteLLM_BudgetTableFull(
        **{
            "budget_id": "budget1",
            "max_budget": 65.0,
            "budget_duration": "2d",
            "created_at": frozen_reset_clock - timedelta(days=3),
        }
    )

    prisma_client: Final = MagicMock()
    prisma_client.writer_db.query_raw = AsyncMock(return_value=[])

    async def get_data_mock(
        *, table_name: str, query_type: str, reset_at: datetime, limit: int, expires: datetime | None = None
    ) -> Sequence[object]:
        if table_name == "budget":
            return [budget1]
        elif table_name == "enduser":
            return endusers
        return []

    prisma_client.get_data = AsyncMock()
    prisma_client.get_data.side_effect = get_data_mock
    prisma_client.update_data = AsyncMock()
    batch_calls: Final = _wire_batcher_for_test(prisma_client)
    _wire_cascade_reads_for_test(prisma_client, endusers=endusers)

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job: Final = ResetBudgetJob(proxy_logging_obj, prisma_client)

    await _await_tasks_spawned_by(job.reset_budget_for_litellm_budget_table())

    assert prisma_client.db.batch_.call_count == 2, "one end-user page, then the cascade in one transaction"

    enduser_writes: Final = [_without_window_guard(c) for c in batch_calls if c["table"] == "enduser"]
    page: Final = {"user_id": {"in": ["user1", "user2", "user3", "user4", "user5", "user6"]}}
    assert enduser_writes == [
        _period_start_write("enduser", page, frozen_reset_clock),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {**page, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": frozen_reset_clock},
        },
    ]

    budget_writes: Final = [c for c in batch_calls if c["table"] == "budget"]
    assert len(budget_writes) == 1
    assert budget_writes[0]["where"] == {"budget_id": "budget1"}
    assert budget_writes[0]["data"]["budget_reset_at"] > frozen_reset_clock

    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_not_called()


@pytest.mark.asyncio
async def test_reset_budget_continues_other_categories_on_failure(frozen_reset_clock):
    key1: Final = _attrify({"id": "key1", "token": "key1", "spend": 10.0, "budget_duration": "60s"})
    key2: Final = _attrify({"id": "key2", "token": "key2", "spend": 15.0, "budget_duration": "60s"})
    user1: Final = _attrify({"id": "user1", "user_id": "user1", "spend": 20.0, "budget_duration": 120})
    user2: Final = _attrify({"id": "user2", "user_id": "user2", "spend": 25.0, "budget_duration": "120s"})
    team1: Final = _attrify({"id": "team1", "team_id": "team1", "spend": 30.0, "budget_duration": "180s"})
    team2: Final = _attrify({"id": "team2", "team_id": "team2", "spend": 35.0, "budget_duration": "180s"})
    enduser1: Final = _attrify({"user_id": "user1", "spend": 25.0, "budget_id": "budget1"})
    budget1: Final = LiteLLM_BudgetTableFull(
        **{
            "budget_id": "budget1",
            "max_budget": 65.0,
            "budget_duration": "2d",
            "created_at": frozen_reset_clock - timedelta(days=3),
        }
    )

    prisma_client: Final = MagicMock()
    prisma_client.writer_db.query_raw = AsyncMock(return_value=[])

    async def fake_get_data(
        *, table_name: str, query_type: str, reset_at: datetime, limit: int, expires: datetime | None = None
    ) -> Sequence[object]:
        if table_name == "key":
            return [key1, key2]
        elif table_name == "user":
            return [user1, user2]
        elif table_name == "team":
            return [team1, team2]
        elif table_name == "budget":
            return [budget1]
        elif table_name == "enduser":
            return [enduser1]
        return []

    prisma_client.get_data = AsyncMock(side_effect=fake_get_data)
    prisma_client.update_data = AsyncMock()
    batch_calls: Final = _wire_batcher_for_test(prisma_client)
    pre_reset_spend: Final = {
        **{k["token"]: k["spend"] for k in [key1, key2]},
        **{u["user_id"]: u["spend"] for u in [user2]},
        **{t["team_id"]: t["spend"] for t in [team1, team2]},
    }
    _wire_cascade_reads_for_test(prisma_client, endusers=[enduser1])
    prisma_client.writer_db.litellm_customermembertable.find_many = AsyncMock(return_value=[])
    prisma_client.writer_db.litellm_customerteamtable.find_many = AsyncMock(return_value=[])
    prisma_client.writer_db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job: Final = ResetBudgetJob(proxy_logging_obj, prisma_client)

    await _await_tasks_spawned_by(job.reset_budget())

    called_tables: Final = {call.kwargs.get("table_name") for call in prisma_client.get_data.await_args_list}
    assert called_tables == {"key", "user", "team", "budget"}
    prisma_client.db.litellm_endusertable.find_many.assert_awaited()

    prisma_client.update_data.assert_not_awaited()

    assert len([c for c in batch_calls if c["table"] == "team_membership"]) == 1
    enduser_writes: Final = [_without_window_guard(c) for c in batch_calls if c["table"] == "enduser"]
    assert enduser_writes == [
        _period_start_write("enduser", {"user_id": {"in": ["user1"]}}, frozen_reset_clock),
        {
            "table": "enduser",
            "op": "update_many",
            "where": {"user_id": {"in": ["user1"]}, "spend": {"gt": 0}},
            "data": {"spend": 0, "budget_period_start": frozen_reset_clock},
        },
    ]

    key_writes: Final = [c for c in batch_calls if c["table"] == "key" and "token" in c["where"]]
    user_writes: Final = [c for c in batch_calls if c["table"] == "user"]
    team_writes: Final = [c for c in batch_calls if c["table"] == "team"]
    assert len(key_writes) == 2
    assert len(user_writes) == 1
    assert user_writes[0]["where"] == {"user_id": "user2", "budget_reset_at": None}
    assert len(team_writes) == 2
    for c in key_writes + user_writes + team_writes:
        assert set(c["data"].keys()) == {"spend", "budget_reset_at"}
        assert c["data"]["spend"] == {"decrement": pre_reset_spend[next(iter(c["where"].values()))]}


@pytest.mark.asyncio
async def test_reset_budget_teams_partial_failure():
    """
    Test that if one team fails to reset, the loop processes both teams and only updates the ones that succeeded.
    We simulate two teams where the first fails and the second is updated.
    """
    team1 = {
        "id": "team1",
        "spend": 30.0,
        "budget_duration": 180,
    }  # Will trigger simulated failure
    team2 = {"id": "team2", "spend": 35.0, "budget_duration": 180}  # Should be updated

    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=[team1, team2])
    prisma_client.update_data = AsyncMock()
    batch_calls = _wire_batcher_for_test(prisma_client)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    # team_id required for the new write path's where clause; _AttrDict for getattr.
    for t in [team1, team2]:
        t.setdefault("team_id", t["id"])
    team1, team2 = _attrify(team1), _attrify(team2)
    pre_reset_spend = team2["spend"]
    prisma_client.get_data = AsyncMock(return_value=[team1, team2])

    async def fake_reset_team(team, current_time, reset_settings=None):
        if team["id"] == "team1":
            raise Exception("Simulated failure for team1")
        else:
            team["spend"] = 0.0
            team["budget_reset_at"] = current_time + timedelta(seconds=team["budget_duration"])
            return team

    with patch.object(ResetBudgetJob, "_reset_budget_for_team", side_effect=fake_reset_team) as mock_reset_team:
        await job.reset_budget_for_litellm_teams()
        await asyncio.sleep(0.1)

    assert mock_reset_team.call_count == 2
    prisma_client.update_data.assert_not_awaited()
    team_writes = [c for c in batch_calls if c["table"] == "team"]
    assert len(team_writes) == 1
    assert team_writes[0]["where"] == {"team_id": "team2", "budget_reset_at": None}
    assert set(team_writes[0]["data"].keys()) == {"spend", "budget_reset_at"}
    assert team_writes[0]["data"]["spend"] == {"decrement": pre_reset_spend}

    failure_hook_calls = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args_list
    assert any(call.kwargs.get("call_type") == "reset_budget_teams" for call in failure_hook_calls)


@pytest.mark.asyncio
async def test_service_logger_keys_success():
    """
    Test that when resetting keys succeeds (all keys are updated) the service
    logger success hook is called with the correct event metadata and no exception is logged.
    """
    keys = [
        _attrify({"id": "key1", "spend": 10.0, "budget_duration": 60, "token": "key1"}),
        _attrify({"id": "key2", "spend": 15.0, "budget_duration": 60, "token": "key2"}),
    ]
    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=keys)
    prisma_client.update_data = AsyncMock()
    _wire_batcher_for_test(prisma_client)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    async def fake_reset_key(key, current_time, reset_settings=None):
        key["spend"] = 0.0
        key["budget_reset_at"] = current_time + timedelta(seconds=key["budget_duration"])
        return key

    with patch.object(
        ResetBudgetJob,
        "_reset_budget_for_key",
        side_effect=fake_reset_key,
    ):
        with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
            await job.reset_budget_for_litellm_keys()
            # Allow async logging task to complete
            await asyncio.sleep(0.1)
            mock_verbose_exc.assert_not_called()

    # Verify success hook call
    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_success_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_keys_found") == len(keys)
    assert event_metadata.get("num_keys_updated") == len(keys)
    assert event_metadata.get("num_keys_failed") == 0
    # Failure hook should not be executed.
    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_not_called()


@pytest.mark.asyncio
async def test_service_logger_keys_failure():
    """
    Test that when a key reset fails the service logger failure hook is called,
    the event metadata reflects the number of keys processed, and that the verbose
    logger exception is called.
    """
    keys = [
        {"id": "key1", "spend": 10.0, "budget_duration": 60},
        {"id": "key2", "spend": 15.0, "budget_duration": 60},
    ]
    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=keys)
    prisma_client.update_data = AsyncMock()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    async def fake_reset_key(key, current_time, reset_settings=None):
        if key["id"] == "key1":
            raise Exception("Simulated failure for key1")
        key["spend"] = 0.0
        key["budget_reset_at"] = current_time + timedelta(seconds=key["budget_duration"])
        return key

    with patch.object(
        ResetBudgetJob,
        "_reset_budget_for_key",
        side_effect=fake_reset_key,
    ):
        with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
            await job.reset_budget_for_litellm_keys()
            await asyncio.sleep(0.1)
            # Expect at least one exception logged (the inner error and the outer catch)
            assert mock_verbose_exc.call_count >= 1
            # Verify exception was logged with correct message
            assert any("Failed to reset budget for key" in str(call.args) for call in mock_verbose_exc.call_args_list)

    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_keys_found") == len(keys)
    # the row payload is deliberately absent: serializing every found row on the
    # event loop is what blocked auth on the sweeping pod
    assert "keys_found" not in event_metadata
    # Success hook should not be called.
    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_not_called()


@pytest.mark.asyncio
async def test_service_logger_users_success():
    """
    Test that when resetting users succeeds the service logger success hook is called with
    the correct metadata and no exception is logged.
    """
    users = [
        _attrify({"id": "user1", "spend": 20.0, "budget_duration": 120, "user_id": "user1"}),
        _attrify({"id": "user2", "spend": 25.0, "budget_duration": 120, "user_id": "user2"}),
    ]
    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=users)
    prisma_client.update_data = AsyncMock()
    _wire_batcher_for_test(prisma_client)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    async def fake_reset_user(user, current_time, reset_settings=None):
        user["spend"] = 0.0
        user["budget_reset_at"] = current_time + timedelta(seconds=user["budget_duration"])
        return user

    with patch.object(
        ResetBudgetJob,
        "_reset_budget_for_user",
        side_effect=fake_reset_user,
    ):
        with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
            await job.reset_budget_for_litellm_users()
            await asyncio.sleep(0.1)
            mock_verbose_exc.assert_not_called()

    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_success_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_users_found") == len(users)
    assert event_metadata.get("num_users_updated") == len(users)
    assert event_metadata.get("num_users_failed") == 0
    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_not_called()


@pytest.mark.asyncio
async def test_service_logger_users_failure():
    """
    Test that a failure during user reset calls the failure hook with appropriate metadata,
    logs the exception, and does not call the success hook.
    """
    users = [
        {"id": "user1", "spend": 20.0, "budget_duration": 120},
        {"id": "user2", "spend": 25.0, "budget_duration": 120},
    ]
    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=users)
    prisma_client.update_data = AsyncMock()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    async def fake_reset_user(user, current_time, reset_settings=None):
        if user["id"] == "user1":
            raise Exception("Simulated failure for user1")
        user["spend"] = 0.0
        user["budget_reset_at"] = current_time + timedelta(seconds=user["budget_duration"])
        return user

    with patch.object(
        ResetBudgetJob,
        "_reset_budget_for_user",
        side_effect=fake_reset_user,
    ):
        with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
            await job.reset_budget_for_litellm_users()
            await asyncio.sleep(0.1)
            # Verify exception logging
            assert mock_verbose_exc.call_count >= 1
            # Verify exception was logged with correct message
            assert any("Failed to reset budget for user" in str(call.args) for call in mock_verbose_exc.call_args_list)

    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_users_found") == len(users)
    assert "users_found" not in event_metadata
    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_not_called()


@pytest.mark.asyncio
async def test_service_logger_teams_success():
    """
    Test that when resetting teams is successful the service logger success hook is called with
    the proper metadata and nothing is logged as an exception.
    """
    teams = [
        _attrify({"id": "team1", "spend": 30.0, "budget_duration": 180, "team_id": "team1"}),
        _attrify({"id": "team2", "spend": 35.0, "budget_duration": 180, "team_id": "team2"}),
    ]
    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=teams)
    prisma_client.update_data = AsyncMock()
    _wire_batcher_for_test(prisma_client)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    async def fake_reset_team(team, current_time, reset_settings=None):
        team["spend"] = 0.0
        team["budget_reset_at"] = current_time + timedelta(seconds=team["budget_duration"])
        return team

    with patch.object(
        ResetBudgetJob,
        "_reset_budget_for_team",
        side_effect=fake_reset_team,
    ):
        with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
            await job.reset_budget_for_litellm_teams()
            await asyncio.sleep(0.1)
            mock_verbose_exc.assert_not_called()

    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_success_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_teams_found") == len(teams)
    assert event_metadata.get("num_teams_updated") == len(teams)
    assert event_metadata.get("num_teams_failed") == 0
    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_not_called()


@pytest.mark.asyncio
async def test_service_logger_teams_failure():
    """
    Test that a failure during team reset triggers the failure hook with proper metadata,
    results in an exception log and no success hook call.
    """
    teams = [
        {"id": "team1", "spend": 30.0, "budget_duration": 180},
        {"id": "team2", "spend": 35.0, "budget_duration": 180},
    ]
    prisma_client = MagicMock()
    prisma_client.get_data = AsyncMock(return_value=teams)
    prisma_client.update_data = AsyncMock()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    async def fake_reset_team(team, current_time, reset_settings=None):
        if team["id"] == "team1":
            raise Exception("Simulated failure for team1")
        team["spend"] = 0.0
        team["budget_reset_at"] = current_time + timedelta(seconds=team["budget_duration"])
        return team

    with patch.object(
        ResetBudgetJob,
        "_reset_budget_for_team",
        side_effect=fake_reset_team,
    ):
        with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
            await job.reset_budget_for_litellm_teams()
            await asyncio.sleep(0.1)
            # Verify exception logging
            assert mock_verbose_exc.call_count >= 1
            # Verify exception was logged with correct message
            assert any("Failed to reset budget for team" in str(call.args) for call in mock_verbose_exc.call_args_list)

    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_teams_found") == len(teams)
    assert "teams_found" not in event_metadata
    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_not_called()


@pytest.mark.asyncio
async def test_service_logger_endusers_success():
    """
    Test that when the budget-tier cascade commits, the service logger success
    hook is called with the correct metadata and no exception is logged.
    """
    endusers = [
        _attrify({"user_id": "user1", "spend": 25.0, "budget_id": "budget1"}),
        _attrify({"user_id": "user2", "spend": 25.0, "budget_id": "budget1"}),
    ]
    budgets = [
        LiteLLM_BudgetTableFull(
            **{
                "budget_id": "budget1",
                "max_budget": 65.0,
                "budget_duration": "2d",
                "created_at": datetime.now(timezone.utc) - timedelta(days=3),
            }
        )
    ]

    async def fake_get_data(*, table_name, query_type, **kwargs):
        if table_name == "budget":
            return budgets
        elif table_name == "enduser":
            return endusers
        return []

    prisma_client = MagicMock()
    prisma_client.writer_db.query_raw = AsyncMock(return_value=[])
    prisma_client.get_data = AsyncMock(side_effect=fake_get_data)
    prisma_client.update_data = AsyncMock()
    batch_calls = _wire_batcher_for_test(prisma_client)
    _wire_cascade_reads_for_test(prisma_client, endusers=endusers)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
        await job.reset_budget_for_litellm_budget_table()
        await asyncio.sleep(0.1)
        mock_verbose_exc.assert_not_called()

    enduser_writes = [_without_window_guard(c) for c in batch_calls if c["table"] == "enduser"]
    assert [write["where"] for write in enduser_writes] == [
        {"user_id": {"in": ["user1", "user2"]}, "spend": {"lte": 0}},
        {"user_id": {"in": ["user1", "user2"]}, "spend": {"gt": 0}},
    ]

    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_success_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_budgets_found") == len(budgets)
    assert event_metadata.get("num_endusers_found") == len(endusers)
    assert event_metadata.get("num_endusers_updated") == len(endusers)
    assert event_metadata.get("num_endusers_failed") == 0
    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_not_called()


@pytest.mark.asyncio
async def test_service_logger_endusers_failure():
    """
    Test that a failed cascade calls the failure hook with the rows it had
    found, logs the exception, and does not call the success hook.
    """
    endusers = [
        _attrify({"user_id": "user1", "spend": 25.0, "budget_id": "budget1"}),
        _attrify({"user_id": "user2", "spend": 25.0, "budget_id": "budget1"}),
    ]
    budgets = [
        LiteLLM_BudgetTableFull(
            **{
                "budget_id": "budget1",
                "max_budget": 65.0,
                "budget_duration": "2d",
                "created_at": datetime.now(timezone.utc) - timedelta(days=3),
            }
        )
    ]

    async def fake_get_data(*, table_name, query_type, **kwargs):
        if table_name == "budget":
            return budgets
        elif table_name == "enduser":
            return endusers
        return []

    prisma_client = MagicMock()
    prisma_client.writer_db.query_raw = AsyncMock(return_value=[])
    prisma_client.get_data = AsyncMock(side_effect=fake_get_data)
    prisma_client.update_data = AsyncMock()
    _wire_batcher_for_test(prisma_client, fail_commit=True)
    _wire_cascade_reads_for_test(prisma_client, endusers=endusers)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    with patch("litellm.proxy.common_utils.reset_budget_job.verbose_proxy_logger.exception") as mock_verbose_exc:
        await job.reset_budget_for_litellm_budget_table()
        await asyncio.sleep(0.1)
        # The log must name the whole cascade, not just end users: the write
        # that failed could have been any of team member / enduser / org / tag
        # spend or the budget_reset_at advance.
        assert mock_verbose_exc.call_count == 1
        assert "budget table cascade" in str(mock_verbose_exc.call_args.args[0])

    proxy_logging_obj.service_logging_obj.async_service_failure_hook.assert_called_once()
    (
        args,
        kwargs,
    ) = proxy_logging_obj.service_logging_obj.async_service_failure_hook.call_args
    event_metadata = kwargs.get("event_metadata", {})
    assert event_metadata.get("num_budgets_found") == len(budgets)
    # Customers are read by the post-commit invalidation walk, which a failed
    # commit never reaches, so a failure reports none touched.
    assert event_metadata.get("num_endusers_found") == 0
    assert "endusers_found" not in event_metadata
    assert "budgets_found" not in event_metadata
    proxy_logging_obj.service_logging_obj.async_service_success_hook.assert_not_called()


@pytest.mark.asyncio
async def test_reset_budget_for_litellm_team_members_called():
    """
    Test that when reset_budget_for_litellm_budget_table is called, team
    members' spend is zeroed as part of the cascade transaction.
    """
    # Arrange
    budget1 = LiteLLM_BudgetTableFull(
        **{
            "budget_id": "budget1",
            "max_budget": 100.0,
            "budget_duration": "1d",
            "created_at": datetime.now(timezone.utc) - timedelta(days=2),
        }
    )

    enduser1 = _attrify({"user_id": "user1", "spend": 25.0, "budget_id": "budget1"})

    prisma_client = MagicMock()

    async def fake_get_data(*, table_name, query_type, **kwargs):
        if table_name == "budget":
            return [budget1]
        elif table_name == "enduser":
            return [enduser1]
        return []

    prisma_client.get_data = AsyncMock(side_effect=fake_get_data)
    prisma_client.update_data = AsyncMock()
    prisma_client.db = MagicMock()
    prisma_client.writer_db.query_raw = AsyncMock(return_value=[])
    batch_calls = _wire_batcher_for_test(prisma_client)
    _wire_cascade_reads_for_test(prisma_client)

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()

    job = ResetBudgetJob(proxy_logging_obj, prisma_client)

    # Act
    await job.reset_budget_for_litellm_budget_table()

    # Assert
    team_member_writes = [c for c in batch_calls if c["table"] == "team_membership"]
    assert len(team_member_writes) == 1
    assert team_member_writes[0]["where"]["budget_id"]["in"] == ["budget1"]
    assert team_member_writes[0]["data"] == {"spend": 0, "budget_period_start": _FROZEN_NOW}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "duration,start,end,next_end",
    (
        ("30d", "2026-07-15T12:00:00Z", "2026-08-14T12:00:00Z", "2026-09-01T04:00:00Z"),
        ("1d", "2026-10-31T16:00:00Z", "2026-11-01T16:00:00Z", "2026-11-02T05:00:00Z"),
    ),
)
async def test_scheduled_rollover_never_reopens_a_manually_cleared_period(
    duration: str, start: str, end: str, next_end: str
) -> None:
    window: Final = {"budget_duration": duration, "max_budget": 1.0, "window_start": start, "reset_at": end}
    store: Final = FakeSpendCounters().store()
    counter: Final = f"spend:key:manual-key:window:{duration}"
    await store.set(counter, 1.0)
    client: Final = MagicMock(spec=PrismaClient)
    client.db = MagicMock()
    client.db.execute_raw = AsyncMock(return_value=1)

    changed: Final = await _reset_inline_window(
        window, "manual-key", store, datetime.fromisoformat(end), BudgetResetSettings(timezone="America/New_York")
    )

    assert get_budget_window_start(changed) == datetime.fromisoformat(end)
    assert datetime.fromisoformat(str(changed["reset_at"])) == datetime.fromisoformat(next_end)
    assert (await store.read(counter))[0] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "duration,saved,expected",
    (
        ("45m", "2026-07-15T11:30:00Z", "2026-07-15T12:15:00Z"),
        ("5h", "2026-07-16T01:00:00Z", "2026-07-16T06:00:00Z"),
        ("45s", "2026-07-15T10:18:30Z", "2026-07-15T10:19:15Z"),
    ),
)
async def test_scalar_and_inline_elapsed_resets_keep_a_full_interval(
    duration: str, saved: str, expected: str
) -> None:
    boundary: Final = datetime.fromisoformat(saved)
    now: Final = boundary + timedelta(seconds=1)
    settings: Final = BudgetResetSettings()
    key: Final = LiteLLM_VerificationToken(
        token="interval-key", spend=10, max_budget=10, budget_duration=duration, budget_reset_at=boundary
    )

    scalar: Final = await ResetBudgetJob._reset_budget_for_key(key, now, settings)
    inline: Final = ResetBudgetJob._next_window_reset(
        {"budget_duration": duration, "reset_at": saved}, now, settings
    )

    assert scalar is not None
    assert scalar.spend == 0
    assert scalar.budget_reset_at == datetime.fromisoformat(expected)
    assert inline == scalar.budget_reset_at


async def _reset_inline_window(
    window: Mapping[str, object], row_id: str, store: SpendCounterStore, now: datetime, settings: BudgetResetSettings
) -> Mapping[str, object]:
    client: Final = _window_prisma_client()
    job: Final = ResetBudgetJob(proxy_logging_obj=MagicMock(), prisma_client=client, reset_settings=settings)
    source: Final = next(source for source in _WINDOW_SOURCES if source.table == "LiteLLM_VerificationToken")
    await job._reset_window_row(source, row_id, (window,), now, store)
    writes: Final = _window_cas_writes(client)
    return TypeAdapter(tuple[dict[str, object], ...]).validate_json(writes[0][3])[0] if writes else window


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "now,previous_reset,expected",
    (
        ("2026-11-01T05:15:00Z", "2026-11-01T05:00:00Z", "2026-11-01T06:00:00Z"),
        ("2026-11-01T06:15:00Z", "2026-11-01T06:00:00Z", "2026-11-01T07:00:00Z"),
    ),
)
async def test_scalar_and_inline_hourly_resets_follow_both_occurrences_of_the_hour(
    now: str, previous_reset: str, expected: str
) -> None:
    instant: Final = datetime.fromisoformat(now)
    settings: Final = BudgetResetSettings(timezone="America/New_York")
    key: Final = LiteLLM_VerificationToken(
        token="hourly-key", spend=10.0, max_budget=10.0, budget_duration="1h",
        budget_reset_at=datetime.fromisoformat(previous_reset),
    )
    window: Final = {"budget_duration": "1h", "max_budget": 10.0, "reset_at": previous_reset}
    client: Final = MagicMock(spec=PrismaClient)
    client.db = MagicMock()
    client.db.execute_raw = AsyncMock(return_value=1)

    scalar: Final = await ResetBudgetJob._reset_budget_for_key(key, instant, settings)
    changed: Final = await _reset_inline_window(window, "hourly-key", FakeSpendCounters().store(), instant, settings)

    assert scalar is not None and scalar.budget_reset_at is not None
    assert scalar.budget_reset_at.astimezone(timezone.utc) == datetime.fromisoformat(expected)
    assert datetime.fromisoformat(str(changed["reset_at"])) == scalar.budget_reset_at.astimezone(timezone.utc)
    assert get_budget_window_start(changed, settings) == datetime.fromisoformat(previous_reset)


@pytest.mark.asyncio
@pytest.mark.parametrize("duration", ("24h", "daily"))
async def test_existing_daily_budgets_stay_on_local_midnight_after_fall_back(duration: str) -> None:
    settings: Final = BudgetResetSettings(timezone="America/New_York")
    zone: Final = ZoneInfo("America/New_York")
    first: Final = datetime(2026, 11, 1, tzinfo=zone).astimezone(timezone.utc)
    key: Final = LiteLLM_VerificationToken(
        token="daily-key", spend=10.0, max_budget=10.0, budget_duration=duration, budget_reset_at=first,
    )
    window: Final = {"budget_duration": duration, "max_budget": 10.0, "reset_at": first.isoformat()}
    client: Final = MagicMock(spec=PrismaClient)
    client.db = MagicMock()
    client.db.execute_raw = AsyncMock(return_value=1)
    for offset in range(4):
        boundary: Final = datetime(2026, 11, 1 + offset, tzinfo=zone).astimezone(timezone.utc)
        expected: Final = datetime(2026, 11, 2 + offset, tzinfo=zone).astimezone(timezone.utc)
        scalar: Final = await ResetBudgetJob._reset_budget_for_key(key, boundary, settings)
        changed: Final = await _reset_inline_window(window, "daily-key", FakeSpendCounters().store(), boundary, settings)
        assert scalar is not None and scalar.budget_reset_at is not None
        assert scalar.budget_reset_at.astimezone(timezone.utc) == expected
        assert datetime.fromisoformat(str(changed["reset_at"])) == expected
        assert get_budget_window_start(changed, settings) == boundary


@pytest.mark.parametrize("unusable_duration", ("2mo", "9999999d"))
def test_a_budget_with_no_next_reset_time_does_not_stop_the_other_budgets_from_resetting(
    reset_budget_job, mock_prisma_client, unusable_duration: str
) -> None:
    mock_prisma_client.data["budget"] = [
        _budget_row(budget_id="unusable", budget_duration=unusable_duration, budget_reset_at=None),
        _budget_row(budget_id="healthy", budget_duration="1d"),
    ]
    mock_prisma_client.db.litellm_endusertable.set_find_many_results(
        [types.SimpleNamespace(user_id="customer", budget_id="healthy", spend=1.0)]
    )

    asyncio.run(reset_budget_job.reset_budget_for_litellm_budget_table())

    assert _replay_spend_writes(_enduser_writes(mock_prisma_client), 1.0) == 0.0
    linked_writes: Final = list(
        itertools.chain.from_iterable(
            _batch_writes(mock_prisma_client, table)
            for table in ("tag", "project", "model_access_group", "org", "team_membership")
        )
    )
    assert linked_writes
    assert all(write["where"]["budget_id"] == {"in": ["healthy"]} for write in linked_writes)
    assert [write["where"] for write in _batch_writes(mock_prisma_client, "budget")] == [{"budget_id": "healthy"}]
