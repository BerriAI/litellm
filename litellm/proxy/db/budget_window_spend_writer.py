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

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import float_of
from litellm.proxy._types import Litellm_EntityType
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    WindowSpendTransaction,
    to_naive_utc,
    window_spend_group_key,
)
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions
from litellm.repositories.budget_window_spend_repository import BudgetWindowSpendRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


_ROLL_WINDOW_SPEND_ROWS_SQL: Final = (
    'UPDATE "LiteLLM_BudgetWindowSpend" AS stored SET '
    "window_start = pending.window_start, spend = 0, "
    "updated_at = ($5::text::timestamptz AT TIME ZONE 'UTC') "
    "FROM (SELECT duration, starts::timestamptz AT TIME ZONE 'UTC' AS window_start "
    "FROM unnest($3::text[], $4::text[]) AS windows(duration, starts)) AS pending "
    "WHERE stored.entity_type = $1 AND stored.entity_id = $2 "
    "AND stored.window_duration = pending.duration AND stored.window_start < pending.window_start"
)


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


class WindowSpendRollTransaction(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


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
        outer_transaction: database_transactions.QueryTransaction | None = None,
    ) -> WindowSeedTotals | None: ...


async def spend_logs_seed_totals(
    prisma_client: "PrismaClient",
    entity_type: str,
    entity_id: str,
    window_start: datetime,
    batch_started_at: datetime | None,
    outer_transaction: database_transactions.QueryTransaction | None = None,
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
    logs: Final = database_rows.SpendLogRowsRepository(
        prisma_client if outer_transaction is None else outer_transaction
    )
    readers: Final = {
        Litellm_EntityType.KEY.value: (logs.key_window_seed, logs.key_window_seed_before_batch),
        Litellm_EntityType.TEAM.value: (logs.team_window_seed, logs.team_window_seed_before_batch),
        Litellm_EntityType.USER.value: (logs.user_window_seed, logs.user_window_seed_before_batch),
    }.get(entity_type)
    if readers is None:
        return None
    unbounded, bounded = readers
    async with db_span("seed_window_spend", "LiteLLM_SpendLogs"):
        rows: Final = (
            await unbounded(entity_id, window_start)
            if batch_started_at is None
            else await bounded(entity_id, window_start, _exclusion_upper_bound(batch_started_at))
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
    outer_transaction: database_transactions.QueryTransaction | None = None,
) -> frozenset[tuple[object, object, object]]:
    async with db_span("select_window_spend_rows", "LiteLLM_BudgetWindowSpend"):
        rows: Final = await database_rows.BudgetWindowSpendRowsRepository(
            prisma_client if outer_transaction is None else outer_transaction
        ).existing_windows(
            tuple(transaction["entity_type"] for transaction in transactions),
            tuple(transaction["entity_id"] for transaction in transactions),
            tuple(transaction["window_duration"] for transaction in transactions),
        )
    return frozenset((row["entity_type"], row["entity_id"], row["window_duration"]) for row in rows or ())


async def _seed_base_for_missing_row(
    prisma_client: "PrismaClient",
    transaction: WindowSpendTransaction,
    existing_primary_keys: frozenset[tuple[object, object, object]],
    spend_logs_aggregate: WindowSpendLogsAggregate,
    outer_transaction: database_transactions.QueryTransaction | None = None,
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
        if outer_transaction is None
        else await spend_logs_aggregate(
            prisma_client=prisma_client,
            entity_type=transaction["entity_type"],
            entity_id=transaction["entity_id"],
            window_start=window_start,
            batch_started_at=_transaction_started_at(transaction),
            outer_transaction=outer_transaction,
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


async def commit_window_spend_updates(
    prisma_client: "PrismaClient",
    transactions: Sequence[WindowSpendTransaction],
    spend_logs_aggregate: WindowSpendLogsAggregate = spend_logs_seed_totals,
    outer_transaction: database_transactions.QueryTransaction | None = None,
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
    existing_primary_keys: Final = await _existing_primary_keys(
        prisma_client=prisma_client,
        transactions=ordered,
        outer_transaction=outer_transaction,
    )
    seed_bases: Final = tuple(
        [
            await _seed_base_for_missing_row(
                prisma_client=prisma_client,
                transaction=transaction,
                existing_primary_keys=existing_primary_keys,
                spend_logs_aggregate=spend_logs_aggregate,
                outer_transaction=outer_transaction,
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
            nullcontext(outer_transaction)
            if outer_transaction is not None
            else database_transactions.transaction(prisma_client, timeout_ms=60000)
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


async def _write_windows(
    database: database_transactions.QueryTransaction,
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
                            await database_rows.BudgetWindowSpendRowsRepository(database).write_and_return_window(
                                *_upsert_params(transaction, seed_base, now),
                            )
                        ),
                        transaction,
                    )
                    for transaction, seed_base in items
                ]
            )
        )
    windows: Final = database_rows.BudgetWindowSpendRowsRepository(database)
    for transaction, seed_base in items:
        await windows.write_window(*_upsert_params(transaction, seed_base, now))
    return ()


async def roll_window_spend_row(
    prisma_client: "PrismaClient",
    entity_type: str,
    entity_id: str,
    window_duration: str,
    new_window_start: datetime,
) -> None:
    """Move a row onto the window that just started and zero its spend.

    Conditional on the stored window_start still being behind the new one so a
    pod that already rolled the row (or increments that arrived under the new
    window) are not clobbered.
    """
    async with db_span("roll_window_spend_row", "LiteLLM_BudgetWindowSpend"):
        await database_rows.BudgetWindowSpendRowsRepository(prisma_client).roll_window(
            entity_type,
            entity_id,
            window_duration,
            to_naive_utc(new_window_start),
            to_naive_utc(datetime.now(timezone.utc)),
        )


async def roll_window_spend_rows(
    transaction: WindowSpendRollTransaction,
    entity_type: str,
    entity_id: str,
    windows: Sequence[tuple[str, datetime]],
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


async def open_window_spend_row(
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
    await BudgetWindowSpendRepository().open(
        entity_type, entity_id, window_duration, window_start, replaces_window_start
    )
