import math
from contextlib import asynccontextmanager
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Final

import pytest

from litellm.proxy.db.budget_window_spend_writer import (
    WindowSeedTotals,
    commit_window_spend_updates,
    open_window_spend_row,
    roll_window_spend_row,
    roll_window_spend_rows,
    spend_logs_seed_totals,
)
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    WindowSpendUpdateQueue,
    build_window_spend_transaction,
    to_wire_payload,
)
from litellm.proxy.db.log_db_metrics import record_db_io

WINDOW_A = datetime(2026, 8, 1, tzinfo=timezone.utc)
WINDOW_B = datetime(2026, 8, 31, tzinfo=timezone.utc)
BATCH_STARTED_AT = datetime(2026, 8, 10, 12, 0, 0, 250_000, tzinfo=timezone.utc)
BEFORE_BATCH = BATCH_STARTED_AT - timedelta(hours=1)

ENTITY_TYPE, ENTITY_ID, WINDOW_DURATION, WINDOW_START, INSERT_SPEND, INCREMENT, NOW = range(7)


class _FakeBatcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def execute_raw(self, query: str, *args: Any) -> None:
        self.calls.append((query, args))


class _FakeDB:
    """Stands in for prisma_client.db; records every statement it is handed."""

    def __init__(
        self,
        existing_rows: list[dict[str, str]] | None = None,
        committed_rows: tuple[Mapping[str, object], ...] = (),
    ) -> None:
        self.existing_rows = existing_rows or []
        self.query_raw_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_raw_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.batcher = _FakeBatcher()
        self.committed = False
        self.committed_rows = iter(committed_rows)

    async def query_raw(self, query: str, *args: Any) -> Sequence[Mapping[str, object]]:
        record_db_io()
        self.query_raw_calls.append((query, args))
        return (next(self.committed_rows),) if "RETURNING" in query else self.existing_rows

    async def execute_raw(self, query: str, *args: Any) -> int:
        record_db_io()
        self.execute_raw_calls.append((query, args))
        return 1

    @asynccontextmanager
    async def _tx(self):
        yield self

    def tx(self, timeout: Any = None):
        return self._tx()

    @asynccontextmanager
    async def _batch(self):
        yield self.batcher
        record_db_io()
        self.committed = True

    def batch_(self):
        return self._batch()


class _FakePrismaClient:
    def __init__(self, db: _FakeDB) -> None:
        self.db = db


class _RecordingAggregate:
    """Stands in for the LiteLLM_SpendLogs seed aggregate. before_batch
    defaults to the full total, the state where none of this batch's own log
    rows have been persisted yet."""

    def __init__(self, total: float = 5.0, before_batch: float | None = None) -> None:
        self.totals = WindowSeedTotals(
            total=total,
            before_batch=total if before_batch is None else before_batch,
        )
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        prisma_client: Any,
        entity_type: str,
        entity_id: str,
        window_start: datetime,
        batch_started_at: datetime | None,
    ) -> WindowSeedTotals | None:
        self.calls.append(
            {
                "entity_type": entity_type,
                "entity_id": entity_id,
                "window_start": window_start,
                "batch_started_at": batch_started_at,
            }
        )
        return self.totals


class _SpendLogsFake:
    """Sums the LiteLLM_SpendLogs rows (request_id, spend, startTime) it holds,
    splitting them at the batch start exactly as the real aggregate's
    SUM(...) FILTER (WHERE startTime < bound) does."""

    def __init__(self, rows: tuple[tuple[str, float, datetime], ...]) -> None:
        self.rows = rows

    async def __call__(
        self,
        prisma_client: Any,
        entity_type: str,
        entity_id: str,
        window_start: datetime,
        batch_started_at: datetime | None,
    ) -> WindowSeedTotals | None:
        return WindowSeedTotals(
            total=math.fsum(spend for _request_id, spend, _started_at in self.rows),
            before_batch=math.fsum(
                spend
                for _request_id, spend, started_at in self.rows
                if batch_started_at is None or started_at < batch_started_at
            ),
        )


def _batch(spend: float, started_at: datetime | None = BATCH_STARTED_AT) -> dict:
    return {
        "entity_type": "key",
        "entity_id": "k1",
        "window_duration": "30d",
        "window_start": "2026-08-01T00:00:00.000000",
        "spend": spend,
        "started_at": None
        if started_at is None
        else started_at.replace(tzinfo=None).isoformat(timespec="microseconds"),
    }


def _existing(entity_type: str, entity_id: str, window_duration: str) -> dict[str, str]:
    return {"entity_type": entity_type, "entity_id": entity_id, "window_duration": window_duration}


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", (False, True))
@pytest.mark.parametrize("already_rolled", (False, True))
@pytest.mark.parametrize("offset", (None, timezone(timedelta(hours=5, minutes=30))))
async def test_alert_snapshots_keep_each_committed_balance_before_the_next_rollover(
    capture: bool, already_rolled: bool, offset: timezone | None
) -> None:
    periods: Final = (
        (datetime(2026, 2, 28, tzinfo=timezone.utc), datetime(2026, 3, 31, tzinfo=timezone.utc), 11.0, 2.0),
        (datetime(2026, 3, 31, tzinfo=timezone.utc), datetime(2026, 4, 30, tzinfo=timezone.utc), 6.0, 6.0),
    )
    rows: Final = tuple(
        dict(
            entity_type="app",
            entity_id="app",
            window_duration="1mo",
            window_start=periods[1][0] if already_rolled else start,
            spend=total,
        )
        for start, _, total, _ in periods
    )
    database: Final = _FakeDB([_existing("app", "app", "1mo")], rows)
    committed: Final = await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(database),
        transactions=WindowSpendUpdateQueue.get_aggregated_window_spend_transactions(
            (
                tuple(
                    {
                        **to_wire_payload(
                            build_window_spend_transaction(
                                "app", "app", "1mo", start, delta, reset_at=reset.isoformat().replace("+00:00", "Z")
                            )
                        ),
                        "window_start": (
                            start.astimezone(offset) if offset else start.replace(tzinfo=None)
                        ).isoformat(),
                    }
                    for start, reset, _, delta in periods
                ),
            )
        ),
        capture_spend=capture,
    )
    assert tuple((row.window_start, row.reset_at, row.spend) for row in committed) == (
        tuple(
            (
                periods[1][0] if already_rolled else start,
                None if already_rolled and start != periods[1][0] else reset,
                total,
            )
            for start, reset, total, _ in periods
        )
        if capture
        else ()
    )


@pytest.mark.asyncio
async def test_no_transactions_touches_no_database():
    db = _FakeDB()

    await commit_window_spend_updates(prisma_client=_FakePrismaClient(db), transactions=())

    assert db.query_raw_calls == []
    assert db.batcher.calls == []


@pytest.mark.asyncio
async def test_missing_row_is_seeded_from_spend_logs_once():
    """A row created mid-window would undercount everything spent before it
    existed, so a brand new primary key inserts the SpendLogs total plus this
    increment."""
    db = _FakeDB(existing_rows=[])
    aggregate = _RecordingAggregate(total=5.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0),),
        spend_logs_aggregate=aggregate,
    )

    assert len(aggregate.calls) == 1
    assert aggregate.calls[0]["entity_type"] == "key"
    assert aggregate.calls[0]["entity_id"] == "k1"
    assert aggregate.calls[0]["window_start"] == WINDOW_A

    ((_, params),) = db.batcher.calls
    assert params[ENTITY_TYPE] == "key"
    assert params[ENTITY_ID] == "k1"
    assert params[WINDOW_DURATION] == "30d"
    assert params[WINDOW_START] == datetime(2026, 8, 1)
    assert params[INSERT_SPEND] == pytest.approx(6.0)
    assert params[INCREMENT] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_existing_row_is_never_reseeded():
    """The seed is a full LiteLLM_SpendLogs scan; running it for a row that is
    already maintained would both cost a scan and double count."""
    db = _FakeDB(existing_rows=[_existing("key", "k1", "30d")])
    aggregate = _RecordingAggregate(total=5.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0),),
        spend_logs_aggregate=aggregate,
    )

    assert aggregate.calls == []
    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(1.0)
    assert params[INCREMENT] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_seed_runs_only_for_the_primary_keys_that_are_missing():
    db = _FakeDB(existing_rows=[_existing("key", "k1", "30d")])
    aggregate = _RecordingAggregate(total=5.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(
            build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0),
            build_window_spend_transaction("team", "t1", "30d", WINDOW_A, 2.0),
        ),
        spend_logs_aggregate=aggregate,
    )

    assert [call["entity_id"] for call in aggregate.calls] == ["t1"]
    assert [call["entity_type"] for call in aggregate.calls] == ["team"]
    by_entity = {params[ENTITY_ID]: params for _, params in db.batcher.calls}
    assert by_entity["k1"][INSERT_SPEND] == pytest.approx(1.0)
    assert by_entity["t1"][INSERT_SPEND] == pytest.approx(7.0)


@pytest.mark.asyncio
async def test_insert_spend_and_increment_differ_only_when_a_row_is_seeded():
    """The conflict arm adds the increment alone so two pods that both seed the
    same new window cannot add the SpendLogs base twice."""
    db = _FakeDB(existing_rows=[])
    aggregate = _RecordingAggregate(total=9.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 0.25),),
        spend_logs_aggregate=aggregate,
    )

    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(9.25)
    assert params[INCREMENT] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_upsert_sql_adds_for_a_current_window_and_replaces_for_a_newer_one():
    """The CASE is the whole contract: an increment at or behind the stored
    window_start accumulates, a newer one restarts the window."""
    db = _FakeDB(existing_rows=[_existing("key", "k1", "30d")])

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0),),
    )

    ((query, _),) = db.batcher.calls
    normalized = " ".join(query.split())
    assert (
        'spend = CASE WHEN "LiteLLM_BudgetWindowSpend".window_start >= EXCLUDED.window_start '
        'THEN "LiteLLM_BudgetWindowSpend".spend + $6 ELSE EXCLUDED.spend END' in normalized
    )
    assert 'window_start = GREATEST("LiteLLM_BudgetWindowSpend".window_start, EXCLUDED.window_start)' in normalized
    assert "ON CONFLICT (entity_type, entity_id, window_duration) DO UPDATE SET" in normalized


@pytest.mark.asyncio
async def test_upsert_never_interpolates_values_into_the_sql():
    db = _FakeDB(existing_rows=[])
    aggregate = _RecordingAggregate(total=0.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(build_window_spend_transaction("key", "'; DROP TABLE x; --", "30d", WINDOW_A, 1.0),),
        spend_logs_aggregate=aggregate,
    )

    ((query, params),) = db.batcher.calls
    assert "DROP TABLE" not in query
    assert params[ENTITY_ID] == "'; DROP TABLE x; --"


@pytest.mark.asyncio
async def test_upserts_are_ordered_by_primary_key_then_window_start():
    """Cross-pod lock ordering, plus an older window must be applied before the
    roll that supersedes it or the roll would be undone."""
    db = _FakeDB(existing_rows=[])
    aggregate = _RecordingAggregate(total=0.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(
            build_window_spend_transaction("team", "t1", "30d", WINDOW_A, 1.0),
            build_window_spend_transaction("key", "k2", "30d", WINDOW_B, 1.0),
            build_window_spend_transaction("key", "k2", "30d", WINDOW_A, 1.0),
            build_window_spend_transaction("key", "k1", "7d", WINDOW_A, 1.0),
        ),
        spend_logs_aggregate=aggregate,
    )

    ordered = [
        (params[ENTITY_TYPE], params[ENTITY_ID], params[WINDOW_DURATION], params[WINDOW_START])
        for _, params in db.batcher.calls
    ]
    assert ordered == [
        ("key", "k1", "7d", datetime(2026, 8, 1)),
        ("key", "k2", "30d", datetime(2026, 8, 1)),
        ("key", "k2", "30d", datetime(2026, 8, 31)),
        ("team", "t1", "30d", datetime(2026, 8, 1)),
    ]


@pytest.mark.asyncio
async def test_existing_row_lookup_sends_every_primary_key_as_array_params():
    db = _FakeDB(existing_rows=[])
    aggregate = _RecordingAggregate(total=0.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(
            build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0),
            build_window_spend_transaction("team", "t1", "7d", WINDOW_A, 1.0),
        ),
        spend_logs_aggregate=aggregate,
    )

    ((query, params),) = db.query_raw_calls
    assert "unnest($1::text[], $2::text[], $3::text[])" in query
    assert params == (("key", "team"), ("k1", "t1"), ("30d", "7d"))


@pytest.mark.asyncio
async def test_all_upserts_are_committed_in_one_transaction():
    db = _FakeDB(existing_rows=[_existing("key", "k1", "30d"), _existing("key", "k2", "30d")])

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(
            build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0),
            build_window_spend_transaction("key", "k2", "30d", WINDOW_A, 2.0),
        ),
    )

    assert len(db.batcher.calls) == 2
    assert db.committed is True


@pytest.mark.asyncio
async def test_unknown_entity_type_contributes_no_seed():
    """Only key and team windows have a LiteLLM_SpendLogs column to aggregate;
    anything else starts from its increment alone."""
    db = _FakeDB(existing_rows=[])

    async def no_such_column(prisma_client, entity_type, entity_id, window_start, batch_started_at):
        return None

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(build_window_spend_transaction("user", "u1", "30d", WINDOW_A, 1.0),),
        spend_logs_aggregate=no_such_column,
    )

    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_unavailable_spend_logs_aggregate_seeds_zero_rather_than_failing():
    db = _FakeDB(existing_rows=[])

    async def unavailable(prisma_client, entity_type, entity_id, window_start, batch_started_at):
        return None

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0),),
        spend_logs_aggregate=unavailable,
    )

    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_roll_window_spend_row_is_conditional_on_the_stored_window_being_older():
    """Unconditional zeroing would wipe increments a pod already applied under
    the new window."""
    db = _FakeDB()

    await roll_window_spend_row(
        prisma_client=_FakePrismaClient(db),
        entity_type="team",
        entity_id="t1",
        window_duration="30d",
        new_window_start=WINDOW_B,
    )

    ((query, params),) = db.execute_raw_calls
    normalized = " ".join(query.split())
    assert "SET window_start = ($4::timestamptz AT TIME ZONE 'UTC'), spend = 0" in normalized
    assert "WHERE entity_type = $1 AND entity_id = $2 AND window_duration = $3" in normalized
    assert "AND window_start < ($4::timestamptz AT TIME ZONE 'UTC')" in normalized
    assert params[:4] == ("team", "t1", "30d", datetime(2026, 8, 31))


@pytest.mark.asyncio
async def test_many_window_rolls_deduplicate_at_the_newest_start_in_one_guarded_update() -> None:
    transaction: Final = _FakeDB()
    shifted: Final = WINDOW_B.astimezone(timezone(timedelta(hours=-7)))

    await roll_window_spend_rows(
        transaction, "team", "t1",
        (("30d", shifted), ("1d", WINDOW_A), ("30d", WINDOW_A), ("30d", WINDOW_B.replace(tzinfo=None))),
    )

    ((query, params),) = transaction.execute_raw_calls
    assert params[:4] == ("team", "t1", ("1d", "30d"), ("2026-08-01T00:00:00+00:00", "2026-08-31T00:00:00+00:00"))
    assert "stored.window_start < pending.window_start" in query
    assert "stored.window_duration = pending.duration" in query
    assert "stored.entity_type = $1 AND stored.entity_id = $2" in query
    await roll_window_spend_rows(transaction, "team", "t1", ())
    assert len(transaction.execute_raw_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("replaces_window_start", "replaced_param"), [(None, None), (WINDOW_A, datetime(2026, 8, 1))])
async def test_open_window_spend_row_moves_only_the_window_the_caller_saw_end(replaces_window_start, replaced_param):
    db = _FakeDB()

    await open_window_spend_row(
        prisma_client=_FakePrismaClient(db),
        entity_type="model_max_budget",
        entity_id="k1",
        window_duration="1d",
        window_start=WINDOW_B,
        replaces_window_start=replaces_window_start,
    )

    ((query, params),) = db.execute_raw_calls
    normalized = " ".join(query.split())
    assert "ON CONFLICT (entity_type, entity_id, window_duration) DO UPDATE" in normalized
    assert normalized.endswith(
        "WHERE \"LiteLLM_BudgetWindowSpend\".window_start <= ($5::timestamptz AT TIME ZONE 'UTC')"
    )
    assert params == ("model_max_budget", "k1", "1d", datetime(2026, 8, 31), replaced_param)


@pytest.mark.asyncio
async def test_seed_receives_the_batch_earliest_start_as_its_cutoff():
    db = _FakeDB(existing_rows=[])
    aggregate = _RecordingAggregate(total=0.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(_batch(3.0),),
        spend_logs_aggregate=aggregate,
    )

    assert aggregate.calls[0]["batch_started_at"] == BATCH_STARTED_AT


@pytest.mark.asyncio
async def test_seed_passes_no_start_bound_when_the_batch_has_none():
    db = _FakeDB(existing_rows=[])
    aggregate = _RecordingAggregate(total=0.0)

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(_batch(1.0, started_at=None),),
        spend_logs_aggregate=aggregate,
    )

    assert aggregate.calls[0]["batch_started_at"] is None


@pytest.mark.asyncio
async def test_new_row_is_not_double_counted_when_the_batch_logs_already_flushed():
    """The spend log writer drains on a ~2s poll while window increments flush
    on the ~10s batch tick, so a new row is normally seeded from a table that
    already holds this batch's rows. Counting them in both places is what made
    a fresh row land at exactly twice the true spend."""
    db = _FakeDB(existing_rows=[])
    already_flushed = _SpendLogsFake(
        rows=(
            ("req-1", 0.000047, BATCH_STARTED_AT),
            ("req-2", 0.000047, BATCH_STARTED_AT + timedelta(seconds=1)),
            ("req-3", 0.000047, BATCH_STARTED_AT + timedelta(seconds=2)),
        ),
    )

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(_batch(0.000141),),
        spend_logs_aggregate=already_flushed,
    )

    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(0.000141)


@pytest.mark.asyncio
async def test_new_row_still_covers_spend_that_predates_the_batch():
    """The exclusion must not throw away the pre-existing spend the seed is for."""
    db = _FakeDB(existing_rows=[])
    spend_logs = _SpendLogsFake(rows=(("older", 0.5, BEFORE_BATCH), ("req-1", 0.000047, BATCH_STARTED_AT)))

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(_batch(0.000047),),
        spend_logs_aggregate=spend_logs,
    )

    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(0.500047)


@pytest.mark.asyncio
async def test_seed_keeps_spend_another_pod_persisted_after_this_batch_started():
    """A concurrent request on another pod can land its spend log after this
    batch started but before this pod seeds the row. Dropping it on a plain
    time cutoff would lose that spend for the rest of the window if that pod
    died before flushing its increment, so the seed takes off only this batch's
    own spend and keeps everything else."""
    db = _FakeDB(existing_rows=[])
    spend_logs = _SpendLogsFake(
        rows=(
            ("older", 0.5, BEFORE_BATCH),
            ("mine", 0.000047, BATCH_STARTED_AT),
            ("other-pod", 0.25, BATCH_STARTED_AT + timedelta(seconds=1)),
        ),
    )

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(_batch(0.000047),),
        spend_logs_aggregate=spend_logs,
    )

    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(0.750047)


@pytest.mark.asyncio
async def test_new_row_is_correct_when_the_batch_logs_have_not_flushed_yet():
    """The other side of the race: rows absent from the aggregate are still
    counted exactly once, by their increment."""
    db = _FakeDB(existing_rows=[])
    nothing_flushed = _SpendLogsFake(rows=())

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(db),
        transactions=(_batch(0.000141),),
        spend_logs_aggregate=nothing_flushed,
    )

    ((_, params),) = db.batcher.calls
    assert params[INSERT_SPEND] == pytest.approx(0.000141)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entity_type, expected_column",
    [("key", "api_key = $1"), ("team", "team_id = $1"), ("user", '"user" = $1')],
)
async def test_seed_aggregate_sql_splits_the_window_at_the_batch_start(entity_type, expected_column):
    db = _FakeDB(existing_rows=[{"total": 1.25, "before_batch": 0.75}])

    totals = await spend_logs_seed_totals(
        prisma_client=_FakePrismaClient(db),
        entity_type=entity_type,
        entity_id="e1",
        window_start=WINDOW_A,
        batch_started_at=BATCH_STARTED_AT,
    )

    assert totals == WindowSeedTotals(total=1.25, before_batch=0.75)
    ((query, params),) = db.query_raw_calls
    normalized = " ".join(query.split())
    assert expected_column in normalized
    assert (
        'FILTER (WHERE EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" delivery '
        'WHERE delivery.request_id = "LiteLLM_SpendLogs".request_id) '
        "OR \"startTime\" < ($3::timestamptz AT TIME ZONE 'UTC'))" in normalized
    )
    assert 'FROM "LiteLLM_SpendLogs"' in normalized
    # startTime is TIMESTAMP(3): the bound is floored to the second so the
    # batch's own earliest row cannot round under it.
    assert params == ("e1", WINDOW_A, datetime(2026, 8, 10, 12, 0, 0))
    # Nothing the caller supplied reaches the statement text.
    assert "e1" not in query


@pytest.mark.asyncio
async def test_seed_aggregate_sums_the_whole_window_without_a_start_bound():
    """A batch with no known start cannot place the split, so both halves are
    the same sum and the seed counts everything; at worst that over-counts one
    batch, which enforcement tolerates, where under-counting is a budget
    bypass."""
    db = _FakeDB(existing_rows=[{"total": 1.25, "before_batch": 1.25}])

    totals = await spend_logs_seed_totals(
        prisma_client=_FakePrismaClient(db),
        entity_type="key",
        entity_id="e1",
        window_start=WINDOW_A,
        batch_started_at=None,
    )

    assert totals == WindowSeedTotals(total=1.25, before_batch=1.25)
    ((query, params),) = db.query_raw_calls
    assert '"startTime" <' not in query
    assert params == ("e1", WINDOW_A)


@pytest.mark.asyncio
async def test_seed_aggregate_returns_none_for_an_entity_type_with_no_spend_logs_column():
    db = _FakeDB(existing_rows=[])

    totals = await spend_logs_seed_totals(
        prisma_client=_FakePrismaClient(db),
        entity_type="unsupported",
        entity_id="u1",
        window_start=WINDOW_A,
        batch_started_at=None,
    )

    assert totals is None
    assert db.query_raw_calls == []


@pytest.mark.asyncio
async def test_seed_aggregate_treats_an_entity_with_no_rows_as_zero():
    db = _FakeDB(existing_rows=[])

    totals = await spend_logs_seed_totals(
        prisma_client=_FakePrismaClient(db),
        entity_type="key",
        entity_id="k-unknown",
        window_start=WINDOW_A,
        batch_started_at=None,
    )

    assert totals == WindowSeedTotals(total=0.0, before_batch=0.0)


@pytest.mark.asyncio
async def test_rolling_a_window_row_renders_a_postgres_update_span(
    postgres_span_names: Callable[[], Awaitable[tuple[str, ...]]],
) -> None:
    await roll_window_spend_row(
        prisma_client=_FakePrismaClient(_FakeDB()),
        entity_type="team",
        entity_id="t1",
        window_duration="30d",
        new_window_start=WINDOW_B,
    )
    assert await postgres_span_names() == ("postgres.update LiteLLM_BudgetWindowSpend",)


@pytest.mark.asyncio
async def test_window_reads_inside_an_enclosing_transaction_use_its_connection():
    client_db = _FakeDB()
    transaction = _FakeDB(existing_rows=[])

    await commit_window_spend_updates(
        prisma_client=_FakePrismaClient(client_db),
        transactions=(build_window_spend_transaction("key", "k1", "30d", WINDOW_A, 1.0, started_at=BATCH_STARTED_AT),),
        outer_transaction=transaction,
    )

    assert client_db.query_raw_calls == []
    assert len(transaction.query_raw_calls) == 2
    assert len(transaction.batcher.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toggle", "expected_total"),
    [
        (None, 8.5),
        (False, 8.5),
        (True, 4.5),
    ],
)
async def test_spend_logs_seed_totals_counts_only_personal_rows_toward_a_user_when_team_spend_is_excluded(
    monkeypatch: pytest.MonkeyPatch,
    toggle: bool | None,
    expected_total: float,
) -> None:
    import re
    import sqlite3
    from contextlib import closing

    import litellm.proxy.proxy_server as ps
    from litellm.proxy.db.budget_window_spend_writer import spend_logs_seed_totals

    if toggle is None:
        monkeypatch.delitem(ps.general_settings, "exclude_team_spend_from_user_spend", raising=False)
    else:
        monkeypatch.setitem(ps.general_settings, "exclude_team_spend_from_user_spend", toggle)

    conn: Final = sqlite3.connect(":memory:")
    conn.execute(
        'CREATE TABLE "LiteLLM_SpendLogs" '
        '(request_id TEXT, "user" TEXT, team_id TEXT, "startTime" TEXT, spend REAL, metadata TEXT)'
    )
    conn.execute('CREATE TABLE "LiteLLM_SpendLogDelivery" (request_id TEXT, state TEXT)')
    conn.executemany(
        'INSERT INTO "LiteLLM_SpendLogs" VALUES (?, ?, ?, ?, ?, ?)',
        [
            ("r-personal-null", "user-1", None, "2026-12-15T01:00:00+00:00", 1.25, None),
            ("r-personal-empty", "user-1", "", "2026-12-15T02:00:00+00:00", 0.75, "{}"),
            ("r-team-1", "user-1", "team-1", "2026-12-15T03:00:00+00:00", 4.00, '{"user_api_key_team_id": "team-1"}'),
            ("r-ui-session", "user-1", "litellm-dashboard", "2026-12-15T03:30:00+00:00", 0.50, "{}"),
            (
                "r-mcp-header-team",
                "user-1",
                "mcp-team",
                "2026-12-15T03:45:00+00:00",
                2.00,
                '{"user_api_key_team_id": "mcp-team", "user_api_key_team_from_mcp_header": true}',
            ),
            ("r-other-user", "user-2", None, "2026-12-15T03:00:00+00:00", 9.00, None),
        ],
    )

    async def execute_against_sqlite(query: str, *args: object) -> tuple[dict[str, float], ...]:
        untimed: Final = re.sub(r"\(\$(\d+)::timestamptz AT TIME ZONE 'UTC'\)", r"$\1", query)
        positional: Final = re.sub(r"\$(\d+)", lambda m: f"?{m.group(1)}", untimed)
        row: Final = conn.execute(
            positional, tuple(arg.isoformat() if isinstance(arg, datetime) else arg for arg in args)
        ).fetchone()
        assert row is not None
        return ({"total": float(row[0]), "before_batch": float(row[1])},)

    with closing(conn):
        seeded: Final = await spend_logs_seed_totals(
            prisma_client=_FakePrismaClient(_FakeDB()),
            entity_type="user",
            entity_id="user-1",
            window_start=datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc),
            batch_started_at=datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc),
            query=execute_against_sqlite,
        )

    assert seeded.total == pytest.approx(expected_total)
    assert seeded.before_batch == pytest.approx(expected_total)
