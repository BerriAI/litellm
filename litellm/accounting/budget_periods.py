import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.accounting.projection import Contribution
from litellm.repositories.accounting_delivery_repository import LedgerTransaction

EntityKey: TypeAlias = tuple[str, tuple[tuple[str, str], ...]]


@dataclass(frozen=True, slots=True)
class _ClockedTable:
    table: str
    key_columns: tuple[str, ...]
    lock_sql: str


def _without_rollover_credit(alias: str) -> str:
    """A reset grants credit from the spend the closed period ended with, so a row whose budget grants credit keeps
    counting a late charge toward its current period, as it always has, rather than lose it from that credit."""
    return (
        f"NOT COALESCE({alias}.max_budget > 0 AND {alias}.rollover_max_budget > {alias}.max_budget "
        f"AND {alias}.rollover_max_budget < 'Infinity'::double precision, false)"
    )


def _locked_row(table: str, column: str, start: str = "e.budget_period_start") -> _ClockedTable:
    return _ClockedTable(
        table,
        (column,),
        f'SELECT e.{column} AS k0, {start} AS budget_period_start FROM "{table}" e '
        f'WHERE e.{column} = ANY($1::text[]) ORDER BY e.{column} COLLATE "C" FOR NO KEY UPDATE OF e',
    )


_CLOCKED_TABLES: Final = (
    _locked_row("LiteLLM_OrganizationTable", "organization_id"),
    _locked_row("LiteLLM_TeamTable", "team_id"),
    _locked_row(
        "LiteLLM_UserTable",
        "user_id",
        f"CASE WHEN {_without_rollover_credit('e')} THEN e.budget_period_start END",
    ),
    _locked_row("LiteLLM_EndUserTable", "user_id"),
    _ClockedTable(
        "LiteLLM_TeamMembership",
        ("team_id", "user_id"),
        "SELECT e.team_id AS k0, e.user_id AS k1, "
        f"CASE WHEN {_without_rollover_credit('b')} THEN e.budget_period_start END AS budget_period_start "
        'FROM "LiteLLM_TeamMembership" e LEFT JOIN "LiteLLM_BudgetTable" b ON b.budget_id = e.budget_id '
        "WHERE (e.team_id, e.user_id) IN (SELECT * FROM unnest($1::text[], $2::text[])) "
        'ORDER BY e.team_id COLLATE "C", e.user_id COLLATE "C" FOR NO KEY UPDATE OF e',
    ),
    _locked_row("LiteLLM_VerificationToken", "token"),
    _locked_row("LiteLLM_ProjectTable", "project_id"),
    _locked_row("LiteLLM_TagTable", "tag_name"),
    _locked_row("LiteLLM_ModelAccessGroupBudgetTable", "access_group_name"),
    _locked_row("LiteLLM_CustomerOrganizationTable", "customer_org_id"),
    _locked_row("LiteLLM_CustomerTeamTable", "customer_team_id"),
    _locked_row("LiteLLM_CustomerMemberTable", "customer_member_id"),
)

_WINDOW_TABLE: Final = "LiteLLM_BudgetWindowSpend"
_WINDOW_KEY_COLUMNS: Final = ("entity_type", "entity_id", "window_duration")
_WINDOW_STARTS_SQL: Final = (
    'SELECT entity_type, entity_id, window_duration, window_start FROM "LiteLLM_BudgetWindowSpend" '
    "WHERE (entity_type, entity_id, window_duration) IN (SELECT * FROM unnest($1::text[], $2::text[], $3::text[])) "
    'ORDER BY entity_type COLLATE "C", entity_id COLLATE "C", window_duration COLLATE "C" FOR NO KEY UPDATE'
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


class _LockedRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    k0: str
    k1: str | None = None
    budget_period_start: datetime | None = None


_LOCKED_ROWS: Final = TypeAdapter(tuple[_LockedRow, ...])


class _WindowStart(BaseModel):
    model_config = ConfigDict(frozen=True)

    entity_type: str
    entity_id: str
    window_duration: str
    window_start: datetime


_WINDOW_STARTS: Final = TypeAdapter(tuple[_WindowStart, ...])
_SERVED_AT: Final = TypeAdapter(datetime)
_DURATION_MS: Final = TypeAdapter(float)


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


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _moment(value: object) -> datetime | None:
    try:
        return _as_utc(_SERVED_AT.validate_python(value))
    except ValidationError:
        return None


def _elapsed(value: object) -> timedelta:
    try:
        return max(timedelta(milliseconds=_DURATION_MS.validate_python(value)), timedelta())
    except (ValidationError, OverflowError, ValueError):
        return timedelta()


def served_at(row: Mapping[str, object]) -> datetime | None:
    """When the charge was incurred, the request's end, which is when the live spend path charges it. Rows queued
    before accounting payloads carried the end have only the start and the duration."""
    end: Final = _moment(row.get("endTime"))
    if end is not None:
        return end
    start: Final = _moment(row.get("startTime"))
    return None if start is None else start + _elapsed(row.get("request_duration_ms"))


def _keys_of(table: _ClockedTable, contributions: tuple[Contribution, ...]) -> tuple[tuple[str, ...], ...]:
    return tuple(
        dict.fromkeys(
            tuple(dict(item.key)[column] for column in table.key_columns)
            for item in contributions
            if item.table == table.table
        )
    )


def _entity_key(table: _ClockedTable, row: _LockedRow) -> EntityKey:
    values: Final = (row.k0, row.k1)
    return table.table, tuple(zip(table.key_columns, (value or "" for value in values)))


async def _table_period_starts(
    transaction: LedgerTransaction, table: _ClockedTable, keys: tuple[tuple[str, ...], ...]
) -> tuple[tuple[EntityKey, datetime], ...]:
    rows: Final = _LOCKED_ROWS.validate_python(
        await transaction.query_raw(table.lock_sql, *(list(column) for column in zip(*keys)))
    )
    return tuple(
        (_entity_key(table, row), _as_utc(row.budget_period_start))
        for row in rows
        if row.budget_period_start is not None
    )


async def current_period_starts(
    transaction: LedgerTransaction, projected: Sequence[ProjectedDelivery], carries_overage: bool
) -> Mapping[EntityKey, datetime]:
    """Locks every charged row that carries a budget, in the order the spend writer locks them, and reads when each
    one's current budget period started from the locked row, which every budget reset that zeroes or lowers its
    spend records. A reset that commits while the lock waits is read with it. With rollover on, every reset carries
    over the spend the closed period ended with, so no period start is read and late charges keep counting as they
    always have."""
    if carries_overage:
        return MappingProxyType({})
    contributions: Final = tuple(chain.from_iterable(delivery.contributions for delivery in projected))
    tables: Final = tuple((table, _keys_of(table, contributions)) for table in _CLOCKED_TABLES)
    starts: Final = tuple([await _table_period_starts(transaction, table, keys) for table, keys in tables if keys])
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


async def current_window_starts(
    transaction: LedgerTransaction, projected: Sequence[ProjectedDelivery]
) -> Mapping[tuple[tuple[str, str], ...], datetime]:
    """Locks every charged budget window row, in the order the window writer locks them, then reads the start of
    the window each row holds now."""
    keys: Final = tuple(
        dict.fromkeys(
            tuple(dict(item.key)[column] for column in _WINDOW_KEY_COLUMNS)
            for item in chain.from_iterable(delivery.contributions for delivery in projected)
            if item.table == _WINDOW_TABLE
        )
    )
    if not keys:
        return MappingProxyType({})
    rows: Final = _WINDOW_STARTS.validate_python(
        await transaction.query_raw(_WINDOW_STARTS_SQL, *(list(column) for column in zip(*keys)))
    )
    return MappingProxyType(
        {
            tuple(zip(_WINDOW_KEY_COLUMNS, (row.entity_type, row.entity_id, row.window_duration))): _as_utc(
                row.window_start
            )
            for row in rows
        }
    )


def _open_window_charge(
    item: Contribution, served: datetime | None, starts: Mapping[tuple[tuple[str, str], ...], datetime]
) -> tuple[Contribution, ...]:
    start: Final = starts.get(item.key)
    if start is None or served is None:
        return (item,)
    if served < start:
        return ()
    stamped: Final = _moment(dict(item.values).get("window_start"))
    if stamped is None or stamped >= start:
        return (item,)
    values: Final = tuple(
        (column, start.isoformat() if column == "window_start" else None if column == "reset_at" else value)
        for column, value in item.values
    )
    return (replace(item, values=values),)


def open_window_charges(
    projected: Iterable[ProjectedDelivery], starts: Mapping[tuple[tuple[str, str], ...], datetime]
) -> tuple[Contribution, ...]:
    """Each budget window charge in the window its row holds now. A charge served before that window started is
    dropped, since its own window already closed. One served since is moved into that window even when its request
    was stamped with the window before, because a proxy reads the window from a cache that can lag the reset."""
    charges: Final = chain.from_iterable(
        ((item, delivery.served_at) for item in delivery.contributions if item.table == _WINDOW_TABLE)
        for delivery in projected
    )
    return tuple(chain.from_iterable(_open_window_charge(item, served, starts) for item, served in charges))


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
