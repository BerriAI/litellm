from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.models.budget_window_spend import BudgetWindowSpend
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import WindowSpendTransaction
from litellm.proxy.hooks.model_budget_shared_windows import DatabaseSharedWindows, SharedWindow
from tests.unit.proxy.rust_auth_stores import RustAuthStores

SPEND_KEY: Final = "virtual_key_spend:key-hash:claude-opus*:1d"
WINDOW_START: Final = datetime(2026, 10, 20, 9, 30, tzinfo=timezone.utc)


WINDOW: Final = ("model_max_budget", SPEND_KEY, "1d")
ROW: Final = BudgetWindowSpend(window_start=WINDOW_START.replace(tzinfo=None), spend=2.5)


class _Sink:
    def __init__(self) -> None:
        self.transactions: tuple[WindowSpendTransaction, ...] = ()

    async def __call__(self, transaction: WindowSpendTransaction) -> None:
        self.transactions = (*self.transactions, transaction)


def _database_windows(connected: bool, sink: _Sink) -> DatabaseSharedWindows:
    return DatabaseSharedWindows(prisma_client_source=lambda: MagicMock() if connected else None, sink=sink)


def test_a_window_is_open_until_its_period_has_passed():
    window: Final = SharedWindow(started_at=WINDOW_START.timestamp(), spend=1.0)
    day: Final = 24 * 60 * 60

    assert window.is_open(budget_duration="1d", now=WINDOW_START.timestamp() + day - 1)
    assert not window.is_open(budget_duration="1d", now=WINDOW_START.timestamp() + day)


@pytest.mark.asyncio
async def test_read_returns_the_stored_window_and_rereads_only_after_the_cache_expires(
    rust_auth_stores: RustAuthStores,
):
    rust_auth_stores.budget_window_spend.reader[WINDOW] = ROW
    windows: Final = _database_windows(True, _Sink())

    first: Final = await windows.read(spend_key=SPEND_KEY, budget_duration="1d")
    second: Final = await windows.read(spend_key=SPEND_KEY, budget_duration="1d")

    assert first == SharedWindow(started_at=WINDOW_START.timestamp(), spend=2.5)
    assert second == first
    assert rust_auth_stores.budget_window_spend.lookups == [(WINDOW, False)]


@pytest.mark.asyncio
async def test_an_unreadable_table_reads_as_no_shared_window(
    rust_auth_stores: RustAuthStores,
):
    rust_auth_stores.budget_window_spend.reader[WINDOW] = RuntimeError("database is down")
    windows: Final = _database_windows(True, _Sink())

    assert await windows.read(spend_key=SPEND_KEY, budget_duration="1d") is None


@pytest.mark.asyncio
async def test_add_queues_the_charge_for_the_window_it_belongs_to():
    sink: Final = _Sink()
    windows: Final = _database_windows(True, sink)

    await windows.add(spend_key=SPEND_KEY, budget_duration="1d", started_at=WINDOW_START.timestamp(), spend=0.25)

    assert len(sink.transactions) == 1
    queued: Final = sink.transactions[0]
    assert (queued["entity_id"], queued["window_duration"], queued["spend"]) == (SPEND_KEY, "1d", 0.25)
    assert datetime.fromisoformat(queued["window_start"]).replace(tzinfo=timezone.utc) == WINDOW_START


@pytest.mark.asyncio
async def test_nothing_is_queued_without_a_database():
    sink: Final = _Sink()
    windows: Final = _database_windows(False, sink)

    await windows.add(spend_key=SPEND_KEY, budget_duration="1d", started_at=WINDOW_START.timestamp(), spend=0.25)

    assert sink.transactions == ()
    assert await windows.read(spend_key=SPEND_KEY, budget_duration="1d") is None


@pytest.mark.asyncio
async def test_open_joins_the_window_another_replica_already_started(
    rust_auth_stores: RustAuthStores,
):
    rust_auth_stores.budget_window_spend.writer[WINDOW] = ROW
    windows: Final = _database_windows(True, _Sink())

    started_at: Final = await windows.open(
        spend_key=SPEND_KEY, budget_duration="1d", now=WINDOW_START.timestamp() + 3600
    )

    assert started_at == WINDOW_START.timestamp()
    assert rust_auth_stores.budget_window_spend.writer[WINDOW] == ROW


@pytest.mark.asyncio
async def test_open_reads_the_window_from_the_writer_while_the_read_replica_lags(
    rust_auth_stores: RustAuthStores,
):
    rust_auth_stores.budget_window_spend.writer[WINDOW] = ROW
    rust_auth_stores.budget_window_spend.reader[WINDOW] = BudgetWindowSpend(
        window_start=WINDOW_START - timedelta(hours=1), spend=1.0
    )
    windows: Final = _database_windows(True, _Sink())

    started_at: Final = await windows.open(
        spend_key=SPEND_KEY, budget_duration="1d", now=WINDOW_START.timestamp() + 3600
    )

    assert started_at == WINDOW_START.timestamp()


@pytest.mark.asyncio
async def test_open_joins_the_window_a_racing_replica_opened_first(
    rust_auth_stores: RustAuthStores,
):
    rust_auth_stores.budget_window_spend.winner = ROW
    windows: Final = _database_windows(True, _Sink())

    started_at: Final = await windows.open(spend_key=SPEND_KEY, budget_duration="1d", now=WINDOW_START.timestamp() + 60)

    assert started_at == WINDOW_START.timestamp()


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_start", [None, WINDOW_START - timedelta(days=2)])
async def test_open_starts_a_window_at_now_when_none_is_open(
    rust_auth_stores: RustAuthStores, stored_start: datetime | None
):
    rust_auth_stores.budget_window_spend.reader = rust_auth_stores.budget_window_spend.writer
    if stored_start is not None:
        rust_auth_stores.budget_window_spend.writer[WINDOW] = BudgetWindowSpend(window_start=stored_start, spend=9.0)
    windows: Final = _database_windows(True, _Sink())

    started_at: Final = await windows.open(spend_key=SPEND_KEY, budget_duration="1d", now=WINDOW_START.timestamp())

    assert started_at == WINDOW_START.timestamp()
    assert rust_auth_stores.budget_window_spend.openings == [(WINDOW, WINDOW_START, stored_start)]
    assert await windows.read(spend_key=SPEND_KEY, budget_duration="1d") == SharedWindow(
        started_at=WINDOW_START.timestamp(), spend=0.0
    )


@pytest.mark.asyncio
async def test_open_starts_this_replicas_own_window_without_a_database():
    windows: Final = _database_windows(False, _Sink())

    assert await windows.open(spend_key=SPEND_KEY, budget_duration="1d", now=WINDOW_START.timestamp()) == (
        WINDOW_START.timestamp()
    )


@pytest.mark.asyncio
async def test_open_reports_no_shared_window_while_the_database_is_unreachable(
    rust_auth_stores: RustAuthStores,
):
    rust_auth_stores.budget_window_spend.writer[WINDOW] = RuntimeError("database is down")
    windows: Final = _database_windows(True, _Sink())

    assert await windows.open(spend_key=SPEND_KEY, budget_duration="1d", now=WINDOW_START.timestamp()) is None
