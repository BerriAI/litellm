import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.accounting.projection import Contribution
from litellm.litellm_core_utils.duration_parser import duration_in_seconds, get_budget_window_start
from litellm.proxy.common_utils.timezone_utils import BudgetResetSettings
from litellm.repositories.accounting_delivery_repository import LedgerTransaction

EntityKey: TypeAlias = tuple[str, tuple[tuple[str, str], ...]]


@dataclass(frozen=True, slots=True)
class _ClockedTable:
    table: str
    key_columns: tuple[str, ...]
    lock_sql: str
    clock_sql: str


_TIER_JOIN: Final = 'LEFT JOIN "LiteLLM_BudgetTable" b ON b.budget_id = e.budget_id'
_TIER_CLOCK: Final = "b.budget_duration AS budget_duration, b.budget_reset_at AS budget_reset_at"
_OWN_CLOCK: Final = "e.budget_duration AS budget_duration, e.budget_reset_at AS budget_reset_at"

_CLOCKED_TABLES: Final = (
    _ClockedTable(
        "LiteLLM_OrganizationTable",
        ("organization_id",),
        'SELECT 1 AS locked FROM "LiteLLM_OrganizationTable" WHERE organization_id = ANY($1::text[]) '
        'ORDER BY organization_id COLLATE "C" FOR UPDATE',
        f'SELECT e.organization_id AS k0, {_TIER_CLOCK} FROM "LiteLLM_OrganizationTable" e {_TIER_JOIN} '
        "WHERE e.organization_id = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_TeamTable",
        ("team_id",),
        'SELECT 1 AS locked FROM "LiteLLM_TeamTable" WHERE team_id = ANY($1::text[]) '
        'ORDER BY team_id COLLATE "C" FOR UPDATE',
        f'SELECT e.team_id AS k0, {_OWN_CLOCK} FROM "LiteLLM_TeamTable" e WHERE e.team_id = ANY($1::text[])',
    ),
    _ClockedTable(
        "LiteLLM_UserTable",
        ("user_id",),
        'SELECT 1 AS locked FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[]) '
        'ORDER BY user_id COLLATE "C" FOR UPDATE',
        f'SELECT e.user_id AS k0, {_OWN_CLOCK} FROM "LiteLLM_UserTable" e WHERE e.user_id = ANY($1::text[])',
    ),
    _ClockedTable(
        "LiteLLM_EndUserTable",
        ("user_id",),
        'SELECT 1 AS locked FROM "LiteLLM_EndUserTable" WHERE user_id = ANY($1::text[]) '
        'ORDER BY user_id COLLATE "C" FOR UPDATE',
        f'SELECT e.user_id AS k0, {_TIER_CLOCK} FROM "LiteLLM_EndUserTable" e {_TIER_JOIN} '
        "WHERE e.user_id = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_TeamMembership",
        ("team_id", "user_id"),
        'SELECT 1 AS locked FROM "LiteLLM_TeamMembership" '
        "WHERE (team_id, user_id) IN (SELECT * FROM unnest($1::text[], $2::text[])) "
        'ORDER BY team_id COLLATE "C", user_id COLLATE "C" FOR UPDATE',
        f'SELECT e.team_id AS k0, e.user_id AS k1, {_TIER_CLOCK} FROM "LiteLLM_TeamMembership" e {_TIER_JOIN} '
        "WHERE (e.team_id, e.user_id) IN (SELECT * FROM unnest($1::text[], $2::text[]))",
    ),
    _ClockedTable(
        "LiteLLM_VerificationToken",
        ("token",),
        'SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE token = ANY($1::text[]) '
        'ORDER BY token COLLATE "C" FOR UPDATE',
        "SELECT e.token AS k0, "
        "CASE WHEN e.budget_duration IS NULL THEN b.budget_duration ELSE e.budget_duration END AS budget_duration, "
        "CASE WHEN e.budget_duration IS NULL THEN b.budget_reset_at ELSE e.budget_reset_at END AS budget_reset_at "
        f'FROM "LiteLLM_VerificationToken" e {_TIER_JOIN} WHERE e.token = ANY($1::text[])',
    ),
    _ClockedTable(
        "LiteLLM_ProjectTable",
        ("project_id",),
        'SELECT 1 AS locked FROM "LiteLLM_ProjectTable" WHERE project_id = ANY($1::text[]) '
        'ORDER BY project_id COLLATE "C" FOR UPDATE',
        f'SELECT e.project_id AS k0, {_TIER_CLOCK} FROM "LiteLLM_ProjectTable" e {_TIER_JOIN} '
        "WHERE e.project_id = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_TagTable",
        ("tag_name",),
        'SELECT 1 AS locked FROM "LiteLLM_TagTable" WHERE tag_name = ANY($1::text[]) '
        'ORDER BY tag_name COLLATE "C" FOR UPDATE',
        f'SELECT e.tag_name AS k0, {_TIER_CLOCK} FROM "LiteLLM_TagTable" e {_TIER_JOIN} '
        "WHERE e.tag_name = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_ModelAccessGroupBudgetTable",
        ("access_group_name",),
        'SELECT 1 AS locked FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE access_group_name = ANY($1::text[]) '
        'ORDER BY access_group_name COLLATE "C" FOR UPDATE',
        f'SELECT e.access_group_name AS k0, {_TIER_CLOCK} FROM "LiteLLM_ModelAccessGroupBudgetTable" e {_TIER_JOIN} '
        "WHERE e.access_group_name = ANY($1::text[])",
    ),
)

_LIFETIME_KEY_SPEND_SQL: Final = """
UPDATE "LiteLLM_VerificationToken" AS e
SET total_spend = e.total_spend + charge.cost
FROM jsonb_to_recordset($1::jsonb) AS charge(token text, cost float8)
WHERE e.token = charge.token
"""

_LIFETIME_MEMBER_SPEND_SQL: Final = """
UPDATE "LiteLLM_TeamMembership" AS e
SET total_spend = GREATEST(e.total_spend, e.spend) + charge.cost
FROM jsonb_to_recordset($1::jsonb) AS charge(team_id text, user_id text, cost float8)
WHERE e.team_id = charge.team_id AND e.user_id = charge.user_id
"""


class _Clock(BaseModel):
    model_config = ConfigDict(frozen=True)

    k0: str
    k1: str | None = None
    budget_duration: str | None = None
    budget_reset_at: datetime | None = None


_CLOCKS: Final = TypeAdapter(tuple[_Clock, ...])
_SERVED_AT: Final = TypeAdapter(datetime)


@dataclass(frozen=True, slots=True)
class ProjectedDelivery:
    served_at: datetime | None
    contributions: tuple[Contribution, ...]


@dataclass(frozen=True, slots=True)
class PeriodCharges:
    """``current`` is every contribution with the spend of charges served before their entity's current budget
    period zeroed, ``closed`` only those zeroed charges, which still count toward lifetime ``total_spend``."""

    current: tuple[Contribution, ...]
    closed: tuple[Contribution, ...]


def served_at(row: Mapping[str, object]) -> datetime | None:
    """When the charge was incurred, the request's end, which is when the live spend path charges it."""
    moment: Final = row.get("endTime") or row.get("startTime")
    try:
        parsed: Final = _SERVED_AT.validate_python(moment)
    except ValidationError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _period_start(clock: _Clock, settings: BudgetResetSettings) -> datetime | None:
    if clock.budget_duration is None or clock.budget_reset_at is None:
        return None
    try:
        _ = duration_in_seconds(clock.budget_duration)
        return get_budget_window_start(
            clock.budget_duration, clock.budget_reset_at, settings.timezone, settings.reset_time_of_day
        )
    except (ValueError, OverflowError):
        return None


def _keys_of(table: _ClockedTable, contributions: tuple[Contribution, ...]) -> tuple[tuple[str, ...], ...]:
    return tuple(
        dict.fromkeys(
            tuple(dict(item.key)[column] for column in table.key_columns)
            for item in contributions
            if item.table == table.table
        )
    )


def _entity_key(table: _ClockedTable, clock: _Clock) -> EntityKey:
    values: Final = (clock.k0, clock.k1)
    return table.table, tuple(zip(table.key_columns, (value or "" for value in values)))


async def _table_period_starts(
    transaction: LedgerTransaction,
    table: _ClockedTable,
    keys: tuple[tuple[str, ...], ...],
    settings: BudgetResetSettings,
) -> tuple[tuple[EntityKey, datetime], ...]:
    columns: Final = tuple(list(column) for column in zip(*keys))
    _ = await transaction.query_raw(table.lock_sql, *columns)
    clocks: Final = _CLOCKS.validate_python(await transaction.query_raw(table.clock_sql, *columns))
    starts: Final = tuple((_entity_key(table, clock), _period_start(clock, settings)) for clock in clocks)
    return tuple((key, start) for key, start in starts if start is not None)


async def current_period_starts(
    transaction: LedgerTransaction,
    contributions: tuple[Contribution, ...],
    settings: BudgetResetSettings,
) -> Mapping[EntityKey, datetime]:
    """Locks every charged row that carries a budget clock, in the order the spend writer locks them, then reads
    when each one's current budget period started. The clock is read after the lock, so a budget reset either
    commits before it or waits for this transaction."""
    tables: Final = tuple((table, _keys_of(table, contributions)) for table in _CLOCKED_TABLES)
    starts: Final = tuple(
        [await _table_period_starts(transaction, table, keys, settings) for table, keys in tables if keys]
    )
    return MappingProxyType(dict(chain.from_iterable(starts)))


def _closed_part(item: Contribution, served: datetime | None, starts: Mapping[EntityKey, datetime]) -> bool:
    start: Final = starts.get((item.table, item.key))
    return served is not None and start is not None and served < start


def _without_spend(item: Contribution) -> Contribution:
    increments: Final = tuple((column, 0.0 if column == "spend" else value) for column, value in item.increments)
    return replace(item, increments=increments)


def split_closed_periods(projected: Iterable[ProjectedDelivery], starts: Mapping[EntityKey, datetime]) -> PeriodCharges:
    flagged: Final = tuple(
        chain.from_iterable(
            ((item, _closed_part(item, delivery.served_at, starts)) for item in delivery.contributions)
            for delivery in projected
        )
    )
    return PeriodCharges(
        current=tuple(_without_spend(item) if closed else item for item, closed in flagged),
        closed=tuple(item for item, closed in flagged if closed),
    )


async def add_lifetime_spend(transaction: LedgerTransaction, closed: Sequence[Contribution]) -> None:
    """Adds charges kept out of the current period to the lifetime ``total_spend`` they still belong to. ``closed``
    holds one contribution per entity, since an ``UPDATE ... FROM`` applies only one source row per target row."""
    keys: Final = tuple(
        {"token": dict(item.key)["token"], "cost": dict(item.increments)["spend"]}
        for item in closed
        if item.table == "LiteLLM_VerificationToken"
    )
    members: Final = tuple(
        {**dict(item.key), "cost": dict(item.increments)["spend"]}
        for item in closed
        if item.table == "LiteLLM_TeamMembership"
    )
    if keys:
        _ = await transaction.execute_raw(_LIFETIME_KEY_SPEND_SQL, json.dumps(keys))
    if members:
        _ = await transaction.execute_raw(_LIFETIME_MEMBER_SPEND_SQL, json.dumps(members))
