"""
Writer for LiteLLM_BudgetWindowSpend.

The table holds one row per configured budget window whose window_start rolls
forward in place, so budget enforcement can read a maintained running total
instead of aggregating LiteLLM_SpendLogs every time a window counter goes cold
(issue #35766). Raw SQL rather than the Prisma upsert helper because the
conditional roll cannot be expressed through the query builder.

Seeding a row that does not exist yet reads LiteLLM_SpendLogs once and takes
off what the increments being flushed will add, so neither source counts the
same request twice. A row therefore lags real spend by at most one flush
interval of increments queued elsewhere: the same lag the SpendLogs aggregate
it replaces (and every other spend column) already has.
"""

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain, groupby
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import float_of
from litellm.proxy._types import Litellm_EntityType
from litellm.proxy.applied_budgets.windows import (
    ADD_WINDOW_SPEND_SQL,
    EXISTING_APPLIED_WINDOWS_SQL,
    ROLL_APPLIED_WINDOWS_SQL,
    windows_may_be_applied,
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    WindowSpendTransaction,
    to_naive_utc,
    window_spend_group_key,
)

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


_SELECT_EXISTING_ROWS_SQL: Final = (
    'SELECT entity_type, entity_id, window_duration FROM "LiteLLM_BudgetWindowSpend" '
    "WHERE (entity_type, entity_id, window_duration) "
    "IN (SELECT * FROM unnest($1::text[], $2::text[], $3::text[]))"
)

_UPSERT_WINDOW_SPEND_SQL: Final = (
    'INSERT INTO "LiteLLM_BudgetWindowSpend" '
    "(entity_type, entity_id, window_duration, window_start, spend, created_at, updated_at) "
    "VALUES ($1, $2, $3, ($4::timestamptz AT TIME ZONE 'UTC'), $5, "
    "($7::timestamptz AT TIME ZONE 'UTC'), ($7::timestamptz AT TIME ZONE 'UTC')) "
    "ON CONFLICT (entity_type, entity_id, window_duration) DO UPDATE SET "
    "spend = CASE "
    'WHEN "LiteLLM_BudgetWindowSpend".window_start >= EXCLUDED.window_start '
    'THEN "LiteLLM_BudgetWindowSpend".spend + $6 '
    "ELSE EXCLUDED.spend "
    "END, "
    'window_start = GREATEST("LiteLLM_BudgetWindowSpend".window_start, EXCLUDED.window_start), '
    "updated_at = ($7::timestamptz AT TIME ZONE 'UTC')"
)

_ROLL_WINDOW_SPEND_SQL: Final = (
    'UPDATE "LiteLLM_BudgetWindowSpend" SET '
    "window_start = ($4::timestamptz AT TIME ZONE 'UTC'), "
    "spend = 0, "
    "updated_at = ($5::timestamptz AT TIME ZONE 'UTC') "
    "WHERE entity_type = $1 AND entity_id = $2 AND window_duration = $3 "
    "AND window_start < ($4::timestamptz AT TIME ZONE 'UTC')"
)

_ROLL_WINDOW_SPEND_ROWS_SQL: Final = (
    'UPDATE "LiteLLM_BudgetWindowSpend" AS stored SET '
    "window_start = pending.window_start, spend = 0, "
    "updated_at = ($5::text::timestamptz AT TIME ZONE 'UTC') "
    "FROM (SELECT duration, starts::timestamptz AT TIME ZONE 'UTC' AS window_start "
    "FROM unnest($3::text[], $4::text[]) AS windows(duration, starts)) AS pending "
    "WHERE stored.entity_type = $1 AND stored.entity_id = $2 "
    "AND stored.window_duration = pending.duration AND stored.window_start < pending.window_start"
)

_OPEN_WINDOW_SPEND_SQL: Final = (
    'INSERT INTO "LiteLLM_BudgetWindowSpend" '
    "(entity_type, entity_id, window_duration, window_start, spend, created_at, updated_at) "
    "VALUES ($1, $2, $3, ($4::timestamptz AT TIME ZONE 'UTC'), 0, "
    "($4::timestamptz AT TIME ZONE 'UTC'), ($4::timestamptz AT TIME ZONE 'UTC')) "
    "ON CONFLICT (entity_type, entity_id, window_duration) DO UPDATE SET "
    "window_start = EXCLUDED.window_start, spend = 0, updated_at = EXCLUDED.updated_at "
    "WHERE \"LiteLLM_BudgetWindowSpend\".window_start <= ($5::timestamptz AT TIME ZONE 'UTC')"
)

_HAS_DELIVERY: Final = 'EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" delivery WHERE delivery.request_id = "LiteLLM_SpendLogs".request_id)'

_SETTLED_SPEND_LOG_FILTER: Final = (
    ' AND NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" delivery '
    'WHERE delivery.request_id = "LiteLLM_SpendLogs".request_id '
    "AND delivery.state IN ('pending', 'parked'))"
)

_SEED_FROM_SPEND_LOGS_KEY_SQL: Final = (
    "SELECT COALESCE(SUM(spend), 0.0) AS total, "
    "COALESCE(SUM(spend) FILTER (WHERE "
    + _HAS_DELIVERY
    + " OR \"startTime\" < ($3::timestamptz AT TIME ZONE 'UTC')), 0.0) "
    "AS before_batch "
    'FROM "LiteLLM_SpendLogs" '
    "WHERE api_key = $1 AND \"startTime\" >= ($2::timestamptz AT TIME ZONE 'UTC')" + _SETTLED_SPEND_LOG_FILTER
)

_SEED_FROM_SPEND_LOGS_TEAM_SQL: Final = (
    "SELECT COALESCE(SUM(spend), 0.0) AS total, "
    "COALESCE(SUM(spend) FILTER (WHERE "
    + _HAS_DELIVERY
    + " OR \"startTime\" < ($3::timestamptz AT TIME ZONE 'UTC')), 0.0) "
    "AS before_batch "
    'FROM "LiteLLM_SpendLogs" '
    "WHERE team_id = $1 AND \"startTime\" >= ($2::timestamptz AT TIME ZONE 'UTC')" + _SETTLED_SPEND_LOG_FILTER
)

_SEED_FROM_SPEND_LOGS_KEY_UNBOUNDED_SQL: Final = (
    "SELECT COALESCE(SUM(spend), 0.0) AS total, COALESCE(SUM(spend), 0.0) AS before_batch "
    'FROM "LiteLLM_SpendLogs" '
    "WHERE api_key = $1 AND \"startTime\" >= ($2::timestamptz AT TIME ZONE 'UTC')" + _SETTLED_SPEND_LOG_FILTER
)

_SEED_FROM_SPEND_LOGS_TEAM_UNBOUNDED_SQL: Final = (
    "SELECT COALESCE(SUM(spend), 0.0) AS total, COALESCE(SUM(spend), 0.0) AS before_batch "
    'FROM "LiteLLM_SpendLogs" '
    "WHERE team_id = $1 AND \"startTime\" >= ($2::timestamptz AT TIME ZONE 'UTC')" + _SETTLED_SPEND_LOG_FILTER
)

_SEED_FROM_SPEND_LOGS_USER_SQL: Final = _SEED_FROM_SPEND_LOGS_TEAM_SQL.replace("team_id =", '"user" =')
_SEED_FROM_SPEND_LOGS_USER_UNBOUNDED_SQL: Final = _SEED_FROM_SPEND_LOGS_TEAM_UNBOUNDED_SQL.replace(
    "team_id =", '"user" ='
)


def _iso_utc(value: datetime) -> str:
    return value.replace(tzinfo=value.tzinfo or timezone.utc).isoformat()


_UPSERT_TRANSACTION_TIMEOUT: Final = timedelta(seconds=60)


class _SeedTotalsRow(TypedDict):
    total: ReadOnly[float | None]
    before_batch: ReadOnly[float | None]


class _ExistingKeyRow(TypedDict):
    entity_type: ReadOnly[str]
    entity_id: ReadOnly[str]
    window_duration: ReadOnly[str]


_SEED_TOTALS_ROWS: Final = TypeAdapter(tuple[_SeedTotalsRow, ...])
_EXISTING_KEY_ROWS: Final = TypeAdapter(tuple[_ExistingKeyRow, ...])


class CommittedWindowSpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    entity_type: str
    entity_id: str
    window_duration: str
    window_start: datetime
    spend: float
    reset_at: datetime | None = None


_COMMITTED_WINDOWS: Final = TypeAdapter(tuple[CommittedWindowSpend, ...])


def _with_charged_reset(
    rows: Sequence[CommittedWindowSpend], transaction: WindowSpendTransaction
) -> tuple[CommittedWindowSpend, ...]:
    reset: Final = transaction.get("reset_at")
    start: Final = to_naive_utc(datetime.fromisoformat(transaction["window_start"]))
    return tuple(
        row.model_copy(update={"reset_at": datetime.fromisoformat(reset.replace("Z", "+00:00"))})
        if reset and to_naive_utc(row.window_start) == start
        else row
        for row in rows
    )


class _SeedTotalsQuery(Protocol):
    async def __call__(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class _ExistingKeysQuery(Protocol):
    async def __call__(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class _UpsertBatch(Protocol):
    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


class _UpsertBatchManager(Protocol):
    async def __aenter__(self) -> _UpsertBatch: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None: ...


class _UpsertTransaction(Protocol):
    def batch_(self) -> _UpsertBatchManager: ...

    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class WindowSpendRollTransaction(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class _UpsertTransactionManager(Protocol):
    async def __aenter__(self) -> _UpsertTransaction: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None: ...


def _seed_totals_query(prisma_client: "PrismaClient") -> _SeedTotalsQuery:
    from litellm.proxy.utils import query_raw_rows

    database: Final = prisma_client.db

    async def query_raw(query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]:
        return await query_raw_rows(database, query, *args)

    return query_raw


def _existing_keys_query(prisma_client: "PrismaClient") -> _ExistingKeysQuery:
    from litellm.proxy.utils import query_raw_rows

    database: Final = prisma_client.db

    async def query_raw(query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]:
        return await query_raw_rows(database, query, *args)

    return query_raw


def _upsert_transaction(prisma_client: "PrismaClient") -> _UpsertTransactionManager:
    return prisma_client.db.tx(timeout=_UPSERT_TRANSACTION_TIMEOUT)


@dataclass(frozen=True, slots=True)
class WindowSeedTotals:
    """The two sums a seed needs: everything persisted for the window, and the
    part of it that predates the batch being flushed."""

    total: float
    before_batch: float


class WindowSpendLogsAggregate(Protocol):
    """Sums LiteLLM_SpendLogs for one entity since window_start, split at the
    batch's earliest request.

    Injected so the flush can be exercised without a database and so the
    expensive aggregate stays swappable.
    """

    async def __call__(
        self,
        prisma_client: "PrismaClient",
        entity_type: str,
        entity_id: str,
        window_start: datetime,
        batch_started_at: datetime | None,
        query: _SeedTotalsQuery | None = None,
    ) -> WindowSeedTotals | None: ...


async def spend_logs_seed_totals(
    prisma_client: "PrismaClient",
    entity_type: str,
    entity_id: str,
    window_start: datetime,
    batch_started_at: datetime | None,
    query: _SeedTotalsQuery | None = None,
) -> WindowSeedTotals | None:
    """LiteLLM_SpendLogs spend for one entity since window_start, both in full
    and up to the start of the batch being flushed, in one scan.

    The spend log writer drains its own queue on a ~2s poll whenever anything
    is queued, while window increments flush on the much slower batch tick, so
    by the time a window row is seeded its batch's log rows are normally
    already in the table. Counting them in the seed and again in the increment
    is what made a fresh row land at twice the true spend.

    Both halves are needed because neither is safe alone: the full sum
    double-counts this batch, and the sum before the batch drops spend another
    pod has already persisted but not yet incremented. _seed_base picks between
    them. Without a known batch start the two are the same sum, so the seed
    counts everything: that can only over-count once, which enforcement
    tolerates, whereas under-counting is a budget bypass.
    """
    queries: Final = (
        (_SEED_FROM_SPEND_LOGS_KEY_SQL, _SEED_FROM_SPEND_LOGS_KEY_UNBOUNDED_SQL)
        if entity_type == Litellm_EntityType.KEY.value
        else (_SEED_FROM_SPEND_LOGS_TEAM_SQL, _SEED_FROM_SPEND_LOGS_TEAM_UNBOUNDED_SQL)
        if entity_type == Litellm_EntityType.TEAM.value
        else (_SEED_FROM_SPEND_LOGS_USER_SQL, _SEED_FROM_SPEND_LOGS_USER_UNBOUNDED_SQL)
        if entity_type == Litellm_EntityType.USER.value
        else None
    )
    if queries is None:
        return None
    read: Final = query or _seed_totals_query(prisma_client)
    async with db_span("seed_window_spend", "LiteLLM_SpendLogs"):
        rows: Final = (
            await read(queries[1], entity_id, window_start)
            if batch_started_at is None
            else await read(
                queries[0],
                entity_id,
                window_start,
                _exclusion_upper_bound(batch_started_at),
            )
        )
    if not rows:
        return WindowSeedTotals(total=0.0, before_batch=0.0)
    return WindowSeedTotals(
        total=float_of(rows[0].get("total") or 0.0),
        before_batch=float_of(rows[0].get("before_batch") or 0.0),
    )


def _exclusion_upper_bound(started_at: datetime) -> datetime:
    """LiteLLM_SpendLogs.startTime is TIMESTAMP(3); floor to the second so a
    millisecond rounding of the batch's own earliest row cannot slip under it."""
    return to_naive_utc(started_at).replace(microsecond=0)


def _primary_key(transaction: WindowSpendTransaction) -> tuple[str, str, str]:
    return (
        transaction["entity_type"],
        transaction["entity_id"],
        transaction["window_duration"],
    )


async def _existing_primary_keys(
    prisma_client: "PrismaClient",
    transactions: tuple[WindowSpendTransaction, ...],
    query: _ExistingKeysQuery | None = None,
) -> frozenset[tuple[object, object, object]]:
    async with db_span("select_window_spend_rows", "LiteLLM_BudgetWindowSpend"):
        rows: Final = await (query or _existing_keys_query(prisma_client))(
            _SELECT_EXISTING_ROWS_SQL,
            tuple(transaction["entity_type"] for transaction in transactions),
            tuple(transaction["entity_id"] for transaction in transactions),
            tuple(transaction["window_duration"] for transaction in transactions),
        )
        applied: Final = (
            await (query or _existing_keys_query(prisma_client))(
                EXISTING_APPLIED_WINDOWS_SQL,
                tuple(transaction["entity_type"] for transaction in transactions),
                tuple(transaction["entity_id"] for transaction in transactions),
                tuple(transaction["window_duration"] for transaction in transactions),
            )
            if windows_may_be_applied()
            else ()
        )
    return frozenset(
        (row["entity_type"], row["entity_id"], row["window_duration"]) for row in (*(rows or ()), *(applied or ()))
    )


async def _seed_base_for_missing_row(
    prisma_client: "PrismaClient",
    transaction: WindowSpendTransaction,
    existing_primary_keys: frozenset[tuple[object, object, object]],
    spend_logs_aggregate: WindowSpendLogsAggregate,
    query: _SeedTotalsQuery | None = None,
) -> float:
    """Spend already recorded for a window that has no row yet.

    This is the LiteLLM_SpendLogs aggregate the window counter reseed runs on
    every cold counter today, but here it runs once per window lifetime and off
    the request path, and it discounts the queued increments so they are
    counted once.
    """
    if _primary_key(transaction) in existing_primary_keys:
        return 0.0
    window_start: Final = datetime.fromisoformat(transaction["window_start"]).replace(tzinfo=timezone.utc)
    totals: Final = (
        await spend_logs_aggregate(
            prisma_client=prisma_client,
            entity_type=transaction["entity_type"],
            entity_id=transaction["entity_id"],
            window_start=window_start,
            batch_started_at=_transaction_started_at(transaction),
        )
        if query is None
        else await spend_logs_aggregate(
            prisma_client=prisma_client,
            entity_type=transaction["entity_type"],
            entity_id=transaction["entity_id"],
            window_start=window_start,
            batch_started_at=_transaction_started_at(transaction),
            query=query,
        )
    )
    if totals is None:
        return 0.0
    return _seed_base(totals=totals, batch_spend=transaction["spend"])


def _seed_base(totals: WindowSeedTotals, batch_spend: float) -> float:
    """What the window already held before the increments about to be applied.

    Subtracting the batch's own spend from the full sum keeps every other
    request in the seed, including the ones another pod persisted and has not
    incremented yet, which a plain cutoff would drop for good if that pod died.
    When this batch's own log rows have not landed yet the subtraction takes
    spend that was never counted, so the sum before the batch is the floor.
    """
    return max(totals.total - batch_spend, totals.before_batch)


def _transaction_started_at(transaction: WindowSpendTransaction) -> datetime | None:
    started_at: Final = transaction.get("started_at")
    if started_at is None:
        return None
    return datetime.fromisoformat(started_at).replace(tzinfo=timezone.utc)


def _upsert_params(
    transaction: WindowSpendTransaction,
    seed_base: float,
    now: datetime,
) -> tuple[str, str, str, datetime, float, float, datetime]:
    """$5 is what a brand new row starts at (pre-existing spend plus this
    increment); $6 is the increment alone, which is all an already-current row
    may add. They are equal for every row that already existed, so a row is
    never seeded twice when two pods flush the same new window."""
    increment: Final = float(transaction["spend"])
    return (
        transaction["entity_type"],
        transaction["entity_id"],
        transaction["window_duration"],
        datetime.fromisoformat(transaction["window_start"]),
        seed_base + increment,
        increment,
        now,
    )


def _upsert(
    transaction: WindowSpendTransaction, seed_base: float, now: datetime
) -> tuple[LiteralString, tuple[object, ...]]:
    """The statement and its values. A worker that left ``off`` lets the statement pick the table from the stored
    state, so the choice is made in the flush transaction."""
    params: Final = _upsert_params(transaction, seed_base, now)
    if not windows_may_be_applied():
        return _UPSERT_WINDOW_SPEND_SQL, params
    reset_at: Final = transaction.get("reset_at")
    return ADD_WINDOW_SPEND_SQL, (
        *params[:3],
        params[3].replace(tzinfo=params[3].tzinfo or timezone.utc).isoformat(),
        *params[4:6],
        now.replace(tzinfo=timezone.utc).isoformat(),
        datetime.fromisoformat(reset_at.replace("Z", "+00:00")).isoformat() if reset_at else None,
    )


def _existing_keys_in(transaction: _UpsertTransaction) -> _ExistingKeysQuery:
    async def query_raw(query: LiteralString, *args: object) -> Sequence[_ExistingKeyRow]:
        return _EXISTING_KEY_ROWS.validate_python(await transaction.query_raw(query, *args))

    return query_raw


def _seed_totals_in(transaction: _UpsertTransaction) -> _SeedTotalsQuery:
    async def query_raw(query: LiteralString, *args: object) -> Sequence[_SeedTotalsRow]:
        return _SEED_TOTALS_ROWS.validate_python(await transaction.query_raw(query, *args))

    return query_raw


def _transaction_reads(transaction: _UpsertTransaction) -> tuple[_ExistingKeysQuery, _SeedTotalsQuery]:
    """Reads made inside an enclosing transaction share its connection, so they cannot wait on it."""
    return _existing_keys_in(transaction), _seed_totals_in(transaction)


async def commit_window_spend_updates(
    prisma_client: "PrismaClient",
    transactions: Sequence[WindowSpendTransaction],
    spend_logs_aggregate: WindowSpendLogsAggregate = spend_logs_seed_totals,
    outer_transaction: _UpsertTransaction | None = None,
    *,
    capture_spend: bool = False,
) -> tuple[CommittedWindowSpend, ...]:
    """Apply aggregated window increments to LiteLLM_BudgetWindowSpend.

    An increment at or behind the row's window_start adds into the row (this is
    how in-flight requests that raced a reset carry into the new window); an
    increment ahead of it rolls the window and starts from that increment.

    Statements are ordered by primary key so concurrent pods take row locks in
    the same order, with window_start breaking ties so an older window is
    applied before the roll that supersedes it.
    """
    if not transactions:
        return ()

    ordered: Final = tuple(sorted(transactions, key=window_spend_group_key))
    reads: Final = _transaction_reads(outer_transaction) if outer_transaction is not None else (None, None)
    existing_primary_keys: Final = await _existing_primary_keys(
        prisma_client=prisma_client,
        transactions=ordered,
        query=reads[0],
    )
    seed_bases: Final = tuple(
        [
            await _seed_base_for_missing_row(
                prisma_client=prisma_client,
                transaction=transaction,
                existing_primary_keys=existing_primary_keys,
                spend_logs_aggregate=spend_logs_aggregate,
                query=reads[1],
            )
            for transaction in ordered
        ]
    )

    now: Final = to_naive_utc(datetime.now(timezone.utc))
    verbose_proxy_logger.debug(
        "Spend tracking - committing %d budget window spend upserts over %d existing rows",
        len(ordered),
        len(existing_primary_keys),
    )
    async with (
        db_span("commit_window_spend_updates", "LiteLLM_BudgetWindowSpend"),
        (
            nullcontext(outer_transaction) if outer_transaction is not None else _upsert_transaction(prisma_client)
        ) as db_transaction,
    ):
        groups: Final = tuple(
            (capture, tuple(items))
            for capture, items in groupby(
                zip(ordered, seed_bases),
                key=lambda item: (
                    capture_spend
                    and item[0]["entity_type"]
                    in ("app", "app_customer_org", "app_customer_member", "app_group", "app_group_customer_org")
                    and item[0]["spend"] > 0
                ),
            )
        )
        return tuple(
            chain.from_iterable(
                [await _write_windows(db_transaction, items, now, capture) for capture, items in groups]
            )
        )


def _returning(statement: LiteralString) -> LiteralString:
    return statement + " RETURNING entity_type, entity_id, window_duration, window_start, spend"


async def _write_windows(
    database: _UpsertTransaction,
    items: tuple[tuple[WindowSpendTransaction, float], ...],
    now: datetime,
    capture: bool,
) -> tuple[CommittedWindowSpend, ...]:
    if capture:
        return tuple(
            chain.from_iterable(
                [
                    _with_charged_reset(
                        _COMMITTED_WINDOWS.validate_python(
                            await database.query_raw(
                                _returning(upsert[0]),
                                *upsert[1],
                            )
                        ),
                        transaction,
                    )
                    for transaction, upsert in [
                        (transaction, _upsert(transaction, seed_base, now)) for transaction, seed_base in items
                    ]
                ]
            )
        )
    async with database.batch_() as batcher:
        for transaction, seed_base in items:
            statement, params = _upsert(transaction, seed_base, now)
            batcher.execute_raw(statement, *params)
    return ()


async def roll_window_spend_row(
    prisma_client: "PrismaClient",
    entity_type: str,
    entity_id: str,
    window_duration: str,
    new_window_start: datetime,
    next_reset_at: datetime | None = None,
) -> None:
    """Move a row onto the window that just started and zero its spend.

    Conditional on the stored window_start still being behind the new one so a
    pod that already rolled the row (or increments that arrived under the new
    window) are not clobbered.
    """
    async with db_span("roll_window_spend_row", "LiteLLM_BudgetWindowSpend"):
        await prisma_client.db.execute_raw(
            _ROLL_WINDOW_SPEND_SQL,
            entity_type,
            entity_id,
            window_duration,
            to_naive_utc(new_window_start),
            to_naive_utc(datetime.now(timezone.utc)),
        )
        if next_reset_at is not None and windows_may_be_applied():
            await prisma_client.db.execute_raw(
                ROLL_APPLIED_WINDOWS_SQL,
                entity_type,
                entity_id,
                [window_duration],
                [_iso_utc(new_window_start)],
                [_iso_utc(next_reset_at)],
            )


async def roll_window_spend_rows(
    transaction: WindowSpendRollTransaction,
    entity_type: str,
    entity_id: str,
    windows: Sequence[tuple[str, datetime]],
    next_resets: Mapping[str, datetime] = MappingProxyType({}),
) -> None:
    """Roll an entity's distinct windows in one statement, within its JSON write transaction."""
    if not windows:
        return
    normalized: Final = tuple((duration, to_naive_utc(start)) for duration, start in windows)
    unique: Final = tuple(
        (duration, max(start for _, start in entries))
        for duration, entries in groupby(sorted(normalized), key=lambda window: window[0])
    )
    async with db_span("roll_window_spend_row", "LiteLLM_BudgetWindowSpend"):
        await transaction.execute_raw(
            _ROLL_WINDOW_SPEND_ROWS_SQL,
            entity_type,
            entity_id,
            tuple(duration for duration, _ in unique),
            tuple(start.replace(tzinfo=timezone.utc).isoformat() for _, start in unique),
            datetime.now(timezone.utc).isoformat(),
        )
        applied: Final = tuple((duration, start) for duration, start in unique if duration in next_resets)
        if applied and windows_may_be_applied():
            await transaction.execute_raw(
                ROLL_APPLIED_WINDOWS_SQL,
                entity_type,
                entity_id,
                [duration for duration, _ in applied],
                [_iso_utc(start) for _, start in applied],
                [_iso_utc(next_resets[duration]) for duration, _ in applied],
            )


async def open_window_spend_row(
    prisma_client: "PrismaClient",
    entity_type: str,
    entity_id: str,
    window_duration: str,
    window_start: datetime,
    replaces_window_start: datetime | None,
) -> None:
    """Start a window at `window_start` unless another writer already started one.

    The row is created when it does not exist, and moved onto the new window only
    while it still holds `replaces_window_start`, the ended window the caller saw.
    A writer that lost the race leaves the winner's window in place, so reading
    the row back gives every writer the same window start.
    """
    async with db_span("open_window_spend_row", "LiteLLM_BudgetWindowSpend"):
        await prisma_client.db.execute_raw(
            _OPEN_WINDOW_SPEND_SQL,
            entity_type,
            entity_id,
            window_duration,
            to_naive_utc(window_start),
            None if replaces_window_start is None else to_naive_utc(replaces_window_start),
        )
