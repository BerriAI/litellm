from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.accounting.delivery_projection import entity_transactions, project_deliveries, tag_spend
from litellm.accounting.projection import Contribution
from litellm.proxy.db.budget_window_spend_writer import CommittedWindowSpend, commit_window_spend_updates
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    WindowSpendTransaction,
    build_window_spend_transaction,
)
from litellm.proxy.db.destructive_migrations import destructive_migration_runner
from litellm.proxy.db.model_usage_rollup import queue_model_usage_upsert
from litellm.proxy.db.rollup_lock_timeout import apply_rollup_lock_timeout
from litellm.proxy.spend_tracking.customer_budget_alerts import CustomerBudgetAlerting
from litellm.repositories.accounting_delivery_repository import DeliveryProjection, LedgerTransaction

if TYPE_CHECKING:
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.utils import PrismaClient, ProxyLogging


_TAG_CREATION_TIMES: Final = """
SELECT tag_name, to_char(created_at, 'YYYY-MM-DD"T"HH24:MI:SS.MS') AS created_at
FROM "LiteLLM_TagTable"
WHERE tag_name = ANY($1::text[])
"""
_DATETIME: Final = TypeAdapter(datetime)


@dataclass(frozen=True, slots=True)
class AppliedDeliveries:
    contributions: tuple[Contribution, ...] = ()
    windows: tuple[CommittedWindowSpend, ...] = ()


def _billed_at(row: Mapping[str, object]) -> datetime:
    """When the request finished. A payload stored before it carried `endTime` falls back to its duration."""
    ended: Final = row.get("endTime")
    if ended is not None:
        return _utc(ended)
    duration: Final = row.get("request_duration_ms")
    started: Final = _utc(row.get("startTime"))
    return started + timedelta(milliseconds=duration) if isinstance(duration, (int, float)) else started


def _utc(value: object) -> datetime:
    parsed: Final = _DATETIME.validate_python(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


async def _tag_spend_since_creation(
    transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...], tag_names: tuple[str, ...]
) -> Mapping[str, float]:
    """Spend per tag, leaving out requests that finished before the tag's row was created."""
    if not tag_names:
        return {}
    created_at: Final = {
        str(row["tag_name"]): _utc(row["created_at"])
        for row in await transaction.query_raw(_TAG_CREATION_TIMES, list(tag_names))
    }
    charges: Final = tuple(
        chain.from_iterable(_charges_since_creation(delivery, created_at) for delivery in deliveries)
    )
    return {
        tag: sum(spend for charged, spend in charges if charged == tag) for tag in created_at.keys() & dict(charges)
    }


def _charges_since_creation(
    delivery: DeliveryProjection, created_at: Mapping[str, datetime]
) -> tuple[tuple[str, float], ...]:
    charges: Final = tag_spend(delivery)
    if not charges:
        return ()
    billed_at: Final = _billed_at(delivery.row)
    return tuple((tag, spend) for tag, spend in charges if tag in created_at and created_at[tag] <= billed_at)


async def apply_deliveries(
    transaction: LedgerTransaction,
    deliveries: tuple[DeliveryProjection, ...],
    *,
    prisma_client: "PrismaClient",
    writer: "DBSpendUpdateWriter",
    proxy_logging_obj: "ProxyLogging",
    lock_timeout_ms: int | None = None,
    backlog: bool = False,
) -> AppliedDeliveries:
    from litellm.proxy.db.db_spend_update_writer import apply_lifetime_spend
    from litellm.proxy.guardrails.usage_tracking import UsageUnitIncrement, UsageUnitKey, upsert_usage_unit_row

    contributions: Final = project_deliveries(deliveries, backlog=backlog)
    await apply_rollup_lock_timeout(transaction, lock_timeout_ms)
    updates: Final = entity_transactions(contributions)
    if backlog:
        await apply_lifetime_spend(transaction, updates)
    else:
        await writer.apply_accounting_entities(
            prisma_client,
            proxy_logging_obj,
            transaction,
            {
                **updates,
                "tag_list_transactions": dict(
                    await _tag_spend_since_creation(
                        transaction, deliveries, tuple(sorted(updates["tag_list_transactions"] or ()))
                    )
                ),
            },
        )
    for table in sorted(DAILY_SPEND_TABLES.values(), key=lambda item: item.name):
        rows = tuple(
            {**dict(item.key), **dict(item.values), **dict(item.increments)}
            for item in contributions
            if item.table == table.name
        )
        merged = merge_by_conflict_key(table, rows)
        for offset in range(0, len(merged), 100):
            sql, params = build_bulk_upsert(
                table, merged[offset : offset + 100], destructive_migration_runner.defaulted_key_columns(table.name)
            )
            async with db_span("upsert_daily_spend", table.name):
                await transaction.execute_raw(sql, *params)
    async with transaction.batch_() as batcher:
        for item in contributions:
            if item.table == "LiteLLM_DailyModelUsage":
                queue_model_usage_upsert(batcher, dict(item.key), dict(item.increments))
    for item in contributions:
        if item.table == "LiteLLM_DailyGuardrailUsageUnits":
            key = dict(item.key)
            counters = dict(item.increments)
            await upsert_usage_unit_row(
                prisma_client,
                UsageUnitKey(key["guardrail_id"], key["date"], key["team_id"], key["api_key"], key["usage_unit"]),
                UsageUnitIncrement(int(counters["units"]), float(counters["cost"]), int(counters["untracked_units"])),
                outer_transaction=transaction,
            )
    windows: Final = tuple(_window(item) for item in contributions if item.table == "LiteLLM_BudgetWindowSpend")
    committed: Final = await commit_window_spend_updates(
        prisma_client, windows, outer_transaction=transaction, capture_spend=bool(CustomerBudgetAlerting.callbacks())
    )
    return AppliedDeliveries(contributions, committed)


def _window(item: Contribution) -> WindowSpendTransaction:
    key: Final = dict(item.key)
    values: Final = dict(item.values)
    started: Final = values["started_at"]
    return build_window_spend_transaction(
        entity_type=key["entity_type"],
        entity_id=key["entity_id"],
        window_duration=key["window_duration"],
        window_start=datetime.fromisoformat((values["window_start"] or "").replace("Z", "+00:00")),
        spend=float(dict(item.increments)["spend"]),
        started_at=datetime.fromisoformat(started.replace("Z", "+00:00")) if started else None,
        reset_at=values.get("reset_at"),
    )
