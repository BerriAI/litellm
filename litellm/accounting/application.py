from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final

import litellm
from litellm.accounting.budget_periods import (
    ProjectedDelivery,
    add_lifetime_spend,
    closed_customers,
    current_period_starts,
    current_window_starts,
    open_window_charges,
    served_at,
    split_closed_periods,
)
from litellm.accounting.delivery_projection import entity_transactions, sum_contributions
from litellm.accounting.projection import Contribution, project
from litellm.proxy.db.budget_window_spend_writer import CommittedWindowSpend, commit_window_spend_updates
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_spend_update_writer import charged_team_ids, lock_teams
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


@dataclass(frozen=True, slots=True)
class AppliedDeliveries:
    """``closed_customers`` are the customers this batch kept a charge from a closed period out of the spend of whose
    rows no budget reset has written, so no reset dropped the counter that may still hold the charge."""

    contributions: tuple[Contribution, ...] = ()
    windows: tuple[CommittedWindowSpend, ...] = ()
    closed_customers: tuple[str, ...] = ()


async def apply_deliveries(
    transaction: LedgerTransaction,
    deliveries: tuple[DeliveryProjection, ...],
    *,
    prisma_client: "PrismaClient",
    writer: "DBSpendUpdateWriter",
    proxy_logging_obj: "ProxyLogging",
    lock_timeout_ms: int | None = None,
) -> AppliedDeliveries:
    from litellm.proxy.guardrails.usage_tracking import UsageUnitIncrement, UsageUnitKey, upsert_usage_unit_row

    projected: Final = tuple(ProjectedDelivery(served_at(item.row), project(item.row)) for item in deliveries)
    charged: Final = sum_contributions(chain.from_iterable(item.contributions for item in projected))
    await apply_rollup_lock_timeout(transaction, lock_timeout_ms)
    await lock_teams(transaction, charged_team_ids(entity_transactions(charged)))
    starts: Final = await current_period_starts(
        transaction, projected, litellm.budget_rollover is True, litellm.max_end_user_budget_id
    )
    charges: Final = split_closed_periods(projected, starts.entities)
    contributions: Final = sum_contributions(charges.current)
    await writer.apply_accounting_entities(
        prisma_client, proxy_logging_obj, transaction, entity_transactions(contributions)
    )
    await add_lifetime_spend(transaction, sum_contributions(charges.closed))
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
    windows: Final = sum_contributions(
        open_window_charges(projected, await current_window_starts(transaction, projected))
    )
    committed: Final = await commit_window_spend_updates(
        prisma_client,
        tuple(_window(item) for item in windows),
        outer_transaction=transaction,
        capture_spend=bool(CustomerBudgetAlerting.callbacks()),
        carry_closed_windows=False,
    )
    return AppliedDeliveries(
        (*(item for item in contributions if item.table != "LiteLLM_BudgetWindowSpend"), *windows),
        committed,
        closed_customers(charges, starts.never_reset_customers),
    )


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
