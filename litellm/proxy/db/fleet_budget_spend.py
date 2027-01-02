"""Replicated spend read for admission. Regional spend counters stay local."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timezone
from time import monotonic
from typing import Final, Protocol
from weakref import WeakKeyDictionary, WeakSet

from litellm.constants import PROXY_DB_LOOKUP_DEADLINE_SECONDS
from litellm.repositories.budget_limits_repository import BudgetLimitsTransaction
from litellm.repositories.spend_log_insert import replicated_budget_entity_id


class FleetBudgetWriter(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...

    def tx(self) -> AbstractAsyncContextManager[BudgetLimitsTransaction]: ...


_SCOPE_COLUMNS: Final[Mapping[str, str]] = {
    "key": "api_key",
    "team": "team_id",
    "user": "user",
    "end_user": "end_user",
}
_WINDOW_SCOPES: Final[Mapping[str, str]] = {"Key": "key", "Team": "team", "User": "user"}
_INACTIVE_RECHECK_SECONDS: Final = 5
_inactive_until: Final[WeakKeyDictionary[FleetBudgetWriter, float]] = WeakKeyDictionary()
_started: Final[WeakSet[FleetBudgetWriter]] = WeakSet()


async def fleet_budget_replication_started(
    writer: FleetBudgetWriter,
    postgres_sqlstate: Callable[[Exception], str | None],
) -> bool:
    from prisma.errors import RawQueryError

    if writer in _started:
        return True
    now: Final = monotonic()
    if _inactive_until.get(writer, 0.0) > now:
        return False
    try:
        rows: Final = await writer.query_raw(
            'SELECT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogReplication" WHERE id = 1) AS started',
        )
    except RawQueryError as error:
        if postgres_sqlstate(error) != "42P01":
            raise
    else:
        if rows and rows[0].get("started") is True:
            _started.add(writer)
            return True
    _inactive_until[writer] = now + _INACTIVE_RECHECK_SECONDS
    return False


async def fleet_key_budget_reset_table_exists(writer: FleetBudgetWriter) -> bool:
    rows: Final = await writer.query_raw("""SELECT to_regclass('"LiteLLM_FleetKeyBudgetReset"') IS NOT NULL AS ready""")
    return bool(rows) and rows[0].get("ready") is True


async def record_fleet_key_budget_reset(tx: BudgetLimitsTransaction, api_key: str, now: datetime) -> None:
    await tx.execute_raw(
        """INSERT INTO "LiteLLM_FleetKeyBudgetReset" ("api_key", "reset_at")
            VALUES ($1, $2::text::timestamptz AT TIME ZONE 'UTC')
            ON CONFLICT ("api_key") DO UPDATE SET "reset_at" =
                GREATEST("LiteLLM_FleetKeyBudgetReset"."reset_at", EXCLUDED."reset_at")""",
        api_key,
        now.isoformat(),
    )


async def read_replica_budget_spend(
    writer: FleetBudgetWriter,
    counter_key: str,
    *,
    postgres_sqlstate: Callable[[Exception], str | None],
    window_entity_type: str | None = None,
    window_entity_id: str | None = None,
    window_start: datetime | None = None,
    local_spend_logs_kept: bool = True,
) -> float | None:
    """None when peers can never count this region's charges, because it writes no spend log rows to publish."""
    scope_and_id: Final = counter_key.partition(":")[2].partition(":")
    use_window_scope: Final = window_entity_type is not None and window_entity_id is not None
    scope: Final = _WINDOW_SCOPES.get(window_entity_type or "", "") if use_window_scope else scope_and_id[0]
    entity_id: Final = window_entity_id if use_window_scope else scope_and_id[2]
    column: Final = _SCOPE_COLUMNS.get(scope)
    if column is None or not entity_id or not await fleet_budget_replication_started(writer, postgres_sqlstate):
        return 0.0
    if not local_spend_logs_kept:
        return None
    return await _read_replica_budget_spend(writer, column, entity_id, window_start)


async def _read_replica_budget_spend(
    writer: FleetBudgetWriter,
    column: str,
    entity_id: str,
    window_start: datetime | None,
) -> float:
    cutoff: Final = (
        window_start.replace(tzinfo=window_start.tzinfo or timezone.utc).isoformat()
        if window_start is not None
        else None
    )
    key_cutoff: Final = (
        ', (SELECT "reset_at" FROM "LiteLLM_FleetKeyBudgetReset" WHERE "api_key" = $1)' if column == "api_key" else ""
    )
    timeout_ms: Final = max(1, int(PROXY_DB_LOOKUP_DEADLINE_SECONDS * 750))
    async with writer.tx() as tx:
        await tx.execute_raw(f"SET LOCAL statement_timeout = {timeout_ms}")
        rows: Final = await tx.query_raw(
            f'''SELECT COALESCE(SUM(spend), 0)::double precision AS spend
                FROM "LiteLLM_FleetBudgetSpend"
                WHERE source_region IS NOT NULL AND "{column}" = $1
                    AND "startTime" >= GREATEST('-infinity'::timestamp,
                        $2::text::timestamptz AT TIME ZONE 'UTC'{key_cutoff})''',
            replicated_budget_entity_id(entity_id),
            cutoff,
        )
    value: Final = rows[0].get("spend") if rows else None
    return float(value) if isinstance(value, int | float) else 0.0
