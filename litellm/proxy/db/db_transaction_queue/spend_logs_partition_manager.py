"""
Manages native Postgres range partitions for the LiteLLM_SpendLogs table.

At high request volume, retention via batched DELETE leaves dead tuples that
autovacuum cannot reclaim fast enough, so the table keeps growing on disk. When
the table is range-partitioned on startTime, dropping old data becomes a
DROP TABLE on a whole partition: an instant metadata operation that returns disk
to the OS immediately, with no tombstones and no vacuum.

This manager only acts when use_spend_logs_partitioning is enabled in
general_settings AND the table is already partitioned (set up via the
litellm/scripts/db/partition_spend_logs.sql runbook). Without both, the cleanup job
keeps the batched-DELETE path, so existing deployments are untouched.
"""

import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    SPEND_LOG_PARTITION_INTERVAL,
    SPEND_LOG_PARTITION_PRECREATE_AHEAD,
)
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

SPEND_LOGS_TABLE: Final = "LiteLLM_SpendLogs"

RemainingTimeoutMs: TypeAlias = Callable[[], "int | None"]
"""
The per-statement bound in milliseconds, or None once the caller's budget is
spent.

Injected rather than passed as a number so it is re-evaluated before EVERY
statement: a value read once at entry would let a loop issue N statements each
bounded by the budget that was left before the first of them, which is not a
bound on the loop at all. The caller owns the policy; this module only asks how
much time it may still use.
"""

PartitionInterval = str  # "day" | "week" | "month"

VALID_PARTITION_INTERVALS: Final = {"day", "week", "month"}

_BOUND_UPPER_RE: Final = re.compile(r"TO \('([^']+)'\)")


def period_start(day: date, interval: PartitionInterval) -> date:
    """First day of the partition period that `day` falls into (UTC)."""
    if interval == "day":
        return day
    if interval == "week":
        return day - timedelta(days=day.weekday())
    if interval == "month":
        return day.replace(day=1)
    raise ValueError(f"Unsupported partition interval: {interval}")


def next_period_start(start: date, interval: PartitionInterval) -> date:
    if interval == "day":
        return start + timedelta(days=1)
    if interval == "week":
        return start + timedelta(days=7)
    if interval == "month":
        if start.month == 12:
            return start.replace(year=start.year + 1, month=1)
        return start.replace(month=start.month + 1)
    raise ValueError(f"Unsupported partition interval: {interval}")


def partition_name(start: date) -> str:
    return f"{SPEND_LOGS_TABLE}_p{start.strftime('%Y%m%d')}"


def upcoming_partitions(today: date, interval: PartitionInterval, ahead: int) -> list[tuple[str, date, date]]:
    """
    Specs (name, lower_inclusive, upper_exclusive) for the current period plus
    the next `ahead` periods, so writes always have a partition to land in.
    """
    specs: Final[list[tuple[str, date, date]]] = []
    start = period_start(today, interval)
    for _ in range(ahead + 1):
        upper = next_period_start(start, interval)
        specs.append((partition_name(start), start, upper))
        start = upper
    return specs


def parse_partition_upper_bound(bound_expr: str) -> datetime | None:
    """
    Upper bound of a Postgres partition from its `pg_get_expr(relpartbound)`
    string, e.g. "FOR VALUES FROM ('2026-06-01 00:00:00') TO ('2026-06-02 00:00:00')".
    Returns None for the DEFAULT partition or anything we cannot parse, so such
    partitions are never selected for dropping.
    """
    if "DEFAULT" in bound_expr.upper():
        return None
    match: Final = _BOUND_UPPER_RE.search(bound_expr)
    if match is None:
        return None
    try:
        return datetime.fromisoformat(match.group(1))
    except ValueError:
        return None


def select_partitions_to_drop(
    partitions: Sequence[tuple[str, str]], cutoff: datetime
) -> tuple[tuple[datetime, str, str], ...]:
    return tuple(
        (upper, name, bound)
        for name, bound in partitions
        if (upper := parse_partition_upper_bound(bound)) is not None and upper <= cutoff
    )


def bounded_tx(
    prisma_client: "PrismaClient", timeout_ms: int, *, lock: bool = False
) -> AbstractAsyncContextManager[database_transactions.QueryTransaction]:
    return database_transactions.transaction(
        prisma_client,
        timeout_ms=timeout_ms + 5000,
        statement_timeout_ms=timeout_ms,
        lock_timeout_ms=timeout_ms if lock else None,
    )


class SpendLogsPartitionManager:
    def __init__(
        self,
        interval: PartitionInterval = SPEND_LOG_PARTITION_INTERVAL,
        precreate_ahead: int = SPEND_LOG_PARTITION_PRECREATE_AHEAD,
    ):
        if interval not in VALID_PARTITION_INTERVALS:
            verbose_proxy_logger.warning(
                "Invalid SPEND_LOG_PARTITION_INTERVAL %r, falling back to 'day'. Supported values: %s",
                interval,
                sorted(VALID_PARTITION_INTERVALS),
            )
            interval = "day"
        self.interval = interval
        self.precreate_ahead = precreate_ahead

    async def is_partitioned(self, prisma_client: "PrismaClient", remaining_timeout_ms: RemainingTimeoutMs) -> bool:
        budget_ms: Final = remaining_timeout_ms()
        if budget_ms is None:
            return False
        try:
            async with bounded_tx(prisma_client, budget_ms) as tx:
                return await database_rows.RetentionRowsRepository(tx).is_partitioned()
        except Exception as e:
            verbose_proxy_logger.warning(
                "Could not determine if %s is partitioned, assuming it is not: %s",
                SPEND_LOGS_TABLE,
                e,
            )
            return False

    @staticmethod
    async def _drop_partition(prisma_client: "PrismaClient", name: str, bound: str, timeout_ms: int) -> None:
        async with bounded_tx(prisma_client, timeout_ms, lock=True) as tx:
            await database_rows.RetentionRowsRepository(tx).drop_partition(name, bound)

    async def ensure_partitions(
        self, prisma_client: "PrismaClient", remaining_timeout_ms: RemainingTimeoutMs
    ) -> list[str]:
        """
        Ensure the current and upcoming partitions exist, returning the names
        now present, including partitions that were already attached.
        """
        ensured: Final[list[str]] = []
        for name, lower, upper in upcoming_partitions(
            datetime.now(timezone.utc).date(), self.interval, self.precreate_ahead
        ):
            budget_ms = remaining_timeout_ms()
            if budget_ms is None:
                verbose_proxy_logger.info("Run budget spent, leaving the remaining partitions for the next run")
                break
            try:
                async with bounded_tx(prisma_client, budget_ms, lock=True) as tx:
                    await database_rows.RetentionRowsRepository(tx).ensure_partition(name, lower, upper)
                ensured.append(name)
            except Exception as e:
                verbose_proxy_logger.error(
                    "Failed to attach spend-log partition %s for [%s, %s): %s. "
                    "If validation of the DEFAULT partition is failing, move any rows in this range out of DEFAULT "
                    "and add a validated CHECK constraint excluding this range to avoid scanning it on attach.",
                    name,
                    lower,
                    upper,
                    e,
                )
        return ensured

    async def _list_partitions(self, prisma_client: "PrismaClient", timeout_ms: int) -> list[tuple[str, str]]:
        async with bounded_tx(prisma_client, timeout_ms) as tx:
            return await database_rows.RetentionRowsRepository(tx).list_partitions()

    async def drop_oldest_partitions_while(
        self,
        prisma_client: "PrismaClient",
        now: datetime,
        remaining_timeout_ms: RemainingTimeoutMs,
        still_over_target: Callable[[], Awaitable[bool]],
    ) -> tuple[str, ...]:
        """
        DROP fully elapsed partitions oldest first until `still_over_target` says the size rule is satisfied.

        Only partitions whose whole range lies before `now` are candidates, so the partition receiving
        current writes and the DEFAULT partition are never dropped. The callback runs after every drop
        because a DROP returns its disk at once, so a re-measure is what tells the loop to stop.
        """
        list_budget_ms: Final = remaining_timeout_ms()
        if list_budget_ms is None:
            return ()
        now_naive: Final = now.astimezone(timezone.utc).replace(tzinfo=None)
        partitions: Final = await self._list_partitions(prisma_client, list_budget_ms)
        elapsed: Final = sorted(select_partitions_to_drop(partitions, now_naive))
        drops: Final = self._drop_each_while(prisma_client, elapsed, remaining_timeout_ms, still_over_target)
        return tuple([name async for name in drops])

    async def _drop_each_while(
        self,
        prisma_client: "PrismaClient",
        elapsed: Sequence[tuple[datetime, str, str]],
        remaining_timeout_ms: RemainingTimeoutMs,
        still_over_target: Callable[[], Awaitable[bool]],
    ) -> AsyncIterator[str]:
        for _, name, bound in elapsed:
            budget_ms: int | None = remaining_timeout_ms()
            if budget_ms is None:
                verbose_proxy_logger.info("Run budget spent, leaving the remaining partitions for the next run")
                return
            try:
                await self._drop_partition(prisma_client, name, bound, budget_ms)
            except Exception as e:  # noqa: BLE001  # a partition this run cannot drop is left for the next one
                verbose_proxy_logger.warning("Failed to drop spend-log partition %s: %s", name, e)
                return
            yield name
            if not await still_over_target():
                return

    async def drop_partitions_older_than(
        self, prisma_client: "PrismaClient", cutoff: datetime, remaining_timeout_ms: RemainingTimeoutMs
    ) -> list[str]:
        """DROP every partition whose whole range is older than `cutoff`."""
        list_budget_ms: Final = remaining_timeout_ms()
        if list_budget_ms is None:
            return []
        cutoff_naive: Final = cutoff.astimezone(timezone.utc).replace(tzinfo=None)
        partitions: Final = await self._list_partitions(prisma_client, list_budget_ms)
        to_drop: Final = select_partitions_to_drop(partitions, cutoff_naive)
        dropped: Final[list[str]] = []
        for _, name, bound in to_drop:
            budget_ms = remaining_timeout_ms()
            if budget_ms is None:
                verbose_proxy_logger.info("Run budget spent, leaving the remaining partitions for the next run")
                break
            try:
                await self._drop_partition(prisma_client, name, bound, budget_ms)
                dropped.append(name)
            except Exception as e:
                verbose_proxy_logger.warning("Failed to drop spend-log partition %s: %s", name, e)
        return dropped
