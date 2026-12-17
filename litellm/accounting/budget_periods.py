import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import chain, product
from operator import itemgetter
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.accounting.projection import Contribution
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.repositories.accounting_delivery_repository import LedgerTransaction

EntityKey: TypeAlias = tuple[str, tuple[tuple[str, str], ...]]


@dataclass(frozen=True, slots=True)
class PeriodClock:
    default_customer_budget_id: str | None
    now: Callable[[], datetime]
    carries_overage: bool


@dataclass(frozen=True, slots=True)
class _ClockQuery:
    columns: tuple[Sequence[str], ...]
    customer_keys: tuple[tuple[str, str], ...]
    default_customer_budget_id: str | None
    checked_at: datetime


def _own_keys(query: _ClockQuery) -> tuple[object, ...]:
    return query.columns


def _own_keys_when_checked(query: _ClockQuery) -> tuple[object, ...]:
    return (*query.columns, query.checked_at.isoformat())


def _customers_with_their_keys(query: _ClockQuery) -> tuple[object, ...]:
    return (
        [customer for customer, _ in query.customer_keys],
        [token for _, token in query.customer_keys],
        query.default_customer_budget_id,
    )


@dataclass(frozen=True, slots=True)
class _ClockedTable:
    table: str
    key_columns: tuple[str, ...]
    lock_sql: str
    clock_sql: str
    clock_args: Callable[[_ClockQuery], tuple[object, ...]] = _own_keys


_TIER_JOIN: Final = 'LEFT JOIN "LiteLLM_BudgetTable" b ON b.budget_id = e.budget_id'
_TIER_CLOCK: Final = (
    "b.budget_duration AS budget_duration, b.budget_reset_at AS budget_reset_at, "
    "b.budget_period_start AS budget_period_start"
)
_OWN_CLOCK: Final = (
    "e.budget_duration AS budget_duration, e.budget_reset_at AS budget_reset_at, "
    "e.budget_period_start AS budget_period_start"
)
_CHECKED_AT: Final = "($2::text::timestamptz AT TIME ZONE 'UTC')"


def _without_rollover_credit(alias: str) -> str:
    """A reset grants credit from the spend the closed period ended with, so a row whose budget grants credit keeps
    counting a late charge toward its current period, as it always has, rather than lose it from that credit."""
    return (
        f"NOT COALESCE({alias}.max_budget > 0 AND {alias}.rollover_max_budget > {alias}.max_budget "
        f"AND {alias}.rollover_max_budget < 'Infinity'::double precision, false)"
    )


def _customer_scope_clock(table: str, id_column: str) -> str:
    """The tier the reset job resets a customer team or member with: an unexpired override that has its own duration,
    else the template, and only while the row has a finite limit to reset against."""
    return (
        f'SELECT e.{id_column} AS k0, {_TIER_CLOCK} FROM "{table}" e '
        'LEFT JOIN "LiteLLM_BudgetTable" o ON o.budget_id = e.budget_override_id '
        f"AND (e.budget_override_expires_at IS NULL OR e.budget_override_expires_at > {_CHECKED_AT}) "
        'LEFT JOIN "LiteLLM_BudgetTable" t ON t.budget_id = e.budget_id '
        'LEFT JOIN "LiteLLM_BudgetTable" b '
        "ON b.budget_id = CASE WHEN o.budget_duration IS NULL THEN e.budget_id ELSE o.budget_id END "
        f"WHERE e.{id_column} = ANY($1::text[]) "
        "AND ABS(COALESCE(o.max_budget, t.max_budget)) < 'Infinity'::double precision"
    )


_CLOCKED_TABLES: Final = (
    _ClockedTable(
        "LiteLLM_OrganizationTable",
        ("organization_id",),
        'SELECT 1 AS locked FROM "LiteLLM_OrganizationTable" WHERE organization_id = ANY($1::text[]) '
        'ORDER BY organization_id COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.organization_id AS k0, {_TIER_CLOCK} FROM "LiteLLM_OrganizationTable" e {_TIER_JOIN} '
        "WHERE e.organization_id = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_TeamTable",
        ("team_id",),
        'SELECT 1 AS locked FROM "LiteLLM_TeamTable" WHERE team_id = ANY($1::text[]) '
        'ORDER BY team_id COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.team_id AS k0, {_OWN_CLOCK} FROM "LiteLLM_TeamTable" e WHERE e.team_id = ANY($1::text[])',
    ),
    _ClockedTable(
        "LiteLLM_UserTable",
        ("user_id",),
        'SELECT 1 AS locked FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[]) '
        'ORDER BY user_id COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.user_id AS k0, {_OWN_CLOCK} FROM "LiteLLM_UserTable" e WHERE e.user_id = ANY($1::text[]) '
        f"AND {_without_rollover_credit('e')}",
    ),
    _ClockedTable(
        "LiteLLM_EndUserTable",
        ("user_id",),
        'SELECT 1 AS locked FROM "LiteLLM_EndUserTable" WHERE user_id = ANY($1::text[]) '
        'ORDER BY user_id COLLATE "C" FOR NO KEY UPDATE',
        f"SELECT e.user_id AS k0, {_TIER_CLOCK} FROM unnest($1::text[], $2::text[]) AS charge(user_id, token) "
        'JOIN "LiteLLM_EndUserTable" e ON e.user_id = charge.user_id '
        "LEFT JOIN LATERAL ("
        'SELECT current.metadata, 0 AS replaced FROM "LiteLLM_VerificationToken" current '
        "WHERE current.token = charge.token "
        "UNION ALL ("
        'SELECT current.metadata, 1 AS replaced FROM "LiteLLM_DeletedVerificationToken" former '
        'JOIN "LiteLLM_VerificationToken" current ON current.key_id = former.key_id '
        "WHERE former.token = charge.token ORDER BY former.deleted_at DESC LIMIT 1"
        ") ORDER BY replaced LIMIT 1"
        ") k ON true "
        'LEFT JOIN "LiteLLM_BudgetTable" b '
        "ON b.budget_id = COALESCE(e.budget_id, $3::text, k.metadata->>'end_user_budget_id')",
        _customers_with_their_keys,
    ),
    _ClockedTable(
        "LiteLLM_TeamMembership",
        ("team_id", "user_id"),
        'SELECT 1 AS locked FROM "LiteLLM_TeamMembership" '
        "WHERE (team_id, user_id) IN (SELECT * FROM unnest($1::text[], $2::text[])) "
        'ORDER BY team_id COLLATE "C", user_id COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.team_id AS k0, e.user_id AS k1, {_TIER_CLOCK} FROM "LiteLLM_TeamMembership" e {_TIER_JOIN} '
        "WHERE (e.team_id, e.user_id) IN (SELECT * FROM unnest($1::text[], $2::text[])) "
        f"AND {_without_rollover_credit('b')}",
    ),
    _ClockedTable(
        "LiteLLM_VerificationToken",
        ("token",),
        'SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE token = ANY($1::text[]) '
        'ORDER BY token COLLATE "C" FOR NO KEY UPDATE',
        "SELECT e.token AS k0, "
        "CASE WHEN e.budget_duration IS NULL THEN b.budget_duration ELSE e.budget_duration END AS budget_duration, "
        "CASE WHEN e.budget_duration IS NULL THEN b.budget_reset_at "
        f"WHEN e.expires IS NULL OR e.expires > {_CHECKED_AT} THEN e.budget_reset_at END AS budget_reset_at, "
        "CASE WHEN e.budget_duration IS NULL THEN b.budget_period_start ELSE e.budget_period_start END "
        "AS budget_period_start "
        f'FROM "LiteLLM_VerificationToken" e {_TIER_JOIN} WHERE e.token = ANY($1::text[])',
        _own_keys_when_checked,
    ),
    _ClockedTable(
        "LiteLLM_ProjectTable",
        ("project_id",),
        'SELECT 1 AS locked FROM "LiteLLM_ProjectTable" WHERE project_id = ANY($1::text[]) '
        'ORDER BY project_id COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.project_id AS k0, {_TIER_CLOCK} FROM "LiteLLM_ProjectTable" e {_TIER_JOIN} '
        "WHERE e.project_id = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_TagTable",
        ("tag_name",),
        'SELECT 1 AS locked FROM "LiteLLM_TagTable" WHERE tag_name = ANY($1::text[]) '
        'ORDER BY tag_name COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.tag_name AS k0, {_TIER_CLOCK} FROM "LiteLLM_TagTable" e {_TIER_JOIN} '
        "WHERE e.tag_name = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_ModelAccessGroupBudgetTable",
        ("access_group_name",),
        'SELECT 1 AS locked FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE access_group_name = ANY($1::text[]) '
        'ORDER BY access_group_name COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.access_group_name AS k0, {_TIER_CLOCK} FROM "LiteLLM_ModelAccessGroupBudgetTable" e {_TIER_JOIN} '
        "WHERE e.access_group_name = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_CustomerOrganizationTable",
        ("customer_org_id",),
        'SELECT 1 AS locked FROM "LiteLLM_CustomerOrganizationTable" WHERE customer_org_id = ANY($1::text[]) '
        'ORDER BY customer_org_id COLLATE "C" FOR NO KEY UPDATE',
        f'SELECT e.customer_org_id AS k0, {_TIER_CLOCK} FROM "LiteLLM_CustomerOrganizationTable" e '
        'LEFT JOIN "LiteLLM_BudgetTable" b ON b.budget_id = e.budget_id AND b.max_budget IS NOT NULL '
        "WHERE e.customer_org_id = ANY($1::text[])",
    ),
    _ClockedTable(
        "LiteLLM_CustomerTeamTable",
        ("customer_team_id",),
        'SELECT 1 AS locked FROM "LiteLLM_CustomerTeamTable" WHERE customer_team_id = ANY($1::text[]) '
        'ORDER BY customer_team_id COLLATE "C" FOR NO KEY UPDATE',
        _customer_scope_clock("LiteLLM_CustomerTeamTable", "customer_team_id"),
        _own_keys_when_checked,
    ),
    _ClockedTable(
        "LiteLLM_CustomerMemberTable",
        ("customer_member_id",),
        'SELECT 1 AS locked FROM "LiteLLM_CustomerMemberTable" WHERE customer_member_id = ANY($1::text[]) '
        'ORDER BY customer_member_id COLLATE "C" FOR NO KEY UPDATE',
        _customer_scope_clock("LiteLLM_CustomerMemberTable", "customer_member_id"),
        _own_keys_when_checked,
    ),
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


class _Clock(BaseModel):
    model_config = ConfigDict(frozen=True)

    k0: str
    k1: str | None = None
    budget_duration: str | None = None
    budget_reset_at: datetime | None = None
    budget_period_start: datetime | None = None


_CLOCKS: Final = TypeAdapter(tuple[_Clock, ...])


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


def _is_due(clock: _Clock, checked_at: datetime) -> bool:
    if clock.budget_duration is None or clock.budget_reset_at is None:
        return False
    try:
        _ = duration_in_seconds(clock.budget_duration)
    except (ValueError, OverflowError):
        return False
    return _as_utc(clock.budget_reset_at) <= checked_at


def _period_start(clock: _Clock, checked_at: datetime) -> datetime | None:
    """A period starts when a reset zeroed the row's spend, which every reset records. A due reset the reset job has
    not run yet may already have zeroed rows that follow the clock, so the new period starts at that reset."""
    if _is_due(clock, checked_at) and clock.budget_reset_at is not None:
        return _as_utc(clock.budget_reset_at)
    return None if clock.budget_period_start is None else _as_utc(clock.budget_period_start)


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
    customer_keys: tuple[tuple[str, str], ...],
    clock: PeriodClock,
) -> tuple[tuple[EntityKey, datetime], ...]:
    columns: Final = tuple(list(column) for column in zip(*keys))
    _ = await transaction.query_raw(table.lock_sql, *columns)
    checked_at: Final = clock.now()
    query: Final = _ClockQuery(columns, customer_keys, clock.default_customer_budget_id, checked_at)
    clocks: Final = _CLOCKS.validate_python(await transaction.query_raw(table.clock_sql, *table.clock_args(query)))
    starts: Final = tuple((_entity_key(table, row), _period_start(row, checked_at)) for row in clocks)
    return tuple((key, start) for key, start in starts if start is not None)


def _charged_ids(delivery: ProjectedDelivery, table: str, column: str) -> tuple[str, ...]:
    return tuple(dict(item.key)[column] for item in delivery.contributions if item.table == table)


def _customer_keys(projected: Sequence[ProjectedDelivery]) -> tuple[tuple[str, str], ...]:
    """Each charged customer with the keys that charged it, since a customer without a budget of its own resets
    with the proxy's default customer budget or, without one, with its key's."""
    pairs: Final = (
        product(
            _charged_ids(delivery, "LiteLLM_EndUserTable", "user_id"),
            _charged_ids(delivery, "LiteLLM_VerificationToken", "token") or ("",),
        )
        for delivery in projected
    )
    return tuple(dict.fromkeys(chain.from_iterable(pairs)))


async def current_period_starts(
    transaction: LedgerTransaction, projected: Sequence[ProjectedDelivery], clock: PeriodClock
) -> Mapping[EntityKey, datetime]:
    """Locks every charged row that carries a budget clock, in the order the spend writer locks them, then reads
    when each one's current budget period started. The clock is read after the lock, so a budget reset either
    commits before it or waits for this transaction. A customer charged through keys with different default
    budgets starts its period at the latest of their starts. With rollover on, every reset carries over the spend
    the closed period ended with, so no period start is read and late charges keep counting as they always have."""
    if clock.carries_overage:
        return MappingProxyType({})
    contributions: Final = tuple(chain.from_iterable(delivery.contributions for delivery in projected))
    customer_keys: Final = _customer_keys(projected)
    tables: Final = tuple((table, _keys_of(table, contributions)) for table in _CLOCKED_TABLES)
    starts: Final = tuple(
        [await _table_period_starts(transaction, table, keys, customer_keys, clock) for table, keys in tables if keys]
    )
    return MappingProxyType(dict(sorted(chain.from_iterable(starts), key=itemgetter(1))))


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
