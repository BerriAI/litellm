"""Each ``budget_limits`` window of a key, team, or user as an applied budget of its own.

The window's rule is a budget row only that window uses, and its progress is one applied budget whose
``budget_reset_at`` is the end of the window it counts. A window that starts at or after that end is a later one,
which is how every statement here tells a current row from one left over from an earlier window.
"""

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.entities import MIGRATED, EntitySpec
from litellm.proxy.applied_budgets.statements import STATE, TAKES_SPEND, is_entity, keys_of, same_keys
from litellm.proxy.applied_budgets.store import followed_state

WINDOWED: Final[tuple[EntitySpec, ...]] = tuple(spec for spec in MIGRATED if spec.has_windows)
_KINDS: Final[LiteralString] = "('key', 'team', 'user')"
_ID: Final[LiteralString] = "'applied-window:' || $1::text || ':' || $2::text || ':' || $3::text"
_AS_UTC: Final[LiteralString] = "::text::timestamptz AT TIME ZONE 'UTC'"

ADD_WINDOW_SPEND_SQL: Final[LiteralString] = f"""
WITH {STATE}, target AS (
    SELECT state.at IN {TAKES_SPEND} AND $1::text IN {_KINDS} AND $8::text IS NOT NULL AS is_applied FROM state
), applied AS (
    INSERT INTO "LiteLLM_AppliedBudget" AS stored (
        id, entity_type, entity_id, budget_id, spend, budget_reset_at, updated_at
    )
    SELECT gen_random_uuid()::text, $1::text, $2::text, {_ID}, $5::float8, $8{_AS_UTC}, $7{_AS_UTC}
    FROM target WHERE target.is_applied
    ON CONFLICT (entity_type, entity_id, budget_id) DO UPDATE SET
        spend = CASE
            WHEN stored.budget_reset_at > ($4{_AS_UTC}) THEN stored.spend + $6::float8 ELSE EXCLUDED.spend
        END,
        budget_reset_at = GREATEST(stored.budget_reset_at, EXCLUDED.budget_reset_at),
        updated_at = EXCLUDED.updated_at
)
INSERT INTO "LiteLLM_BudgetWindowSpend" AS stored (
    entity_type, entity_id, window_duration, window_start, spend, created_at, updated_at
)
SELECT $1::text, $2::text, $3::text, $4{_AS_UTC}, $5::float8, $7{_AS_UTC}, $7{_AS_UTC}
FROM target WHERE NOT target.is_applied
ON CONFLICT (entity_type, entity_id, window_duration) DO UPDATE SET
    spend = CASE
        WHEN stored.window_start >= EXCLUDED.window_start THEN stored.spend + $6::float8 ELSE EXCLUDED.spend
    END,
    window_start = GREATEST(stored.window_start, EXCLUDED.window_start),
    updated_at = EXCLUDED.updated_at
"""

EXISTING_APPLIED_WINDOWS_SQL: Final[LiteralString] = """
SELECT w.entity_type, w.entity_id, w.window_duration
FROM unnest($1::text[], $2::text[], $3::text[]) AS w(entity_type, entity_id, window_duration)
JOIN "LiteLLM_AppliedBudget" AS a
    ON a.entity_type = w.entity_type AND a.entity_id = w.entity_id
   AND a.budget_id = 'applied-window:' || w.entity_type || ':' || w.entity_id || ':' || w.window_duration
"""

APPLIED_WINDOW_SPEND_SQL: Final[LiteralString] = f"""
SELECT a.spend FROM "LiteLLM_AppliedBudget" AS a
WHERE a.entity_type = $1::text AND a.entity_id = $2::text AND a.budget_id = {_ID}
    AND a.budget_reset_at > ($4{_AS_UTC})
"""

ROLL_APPLIED_WINDOWS_SQL: Final[LiteralString] = f"""
UPDATE "LiteLLM_AppliedBudget" AS a
SET spend = 0, budget_reset_at = w.reset_at{_AS_UTC}, updated_at = NOW() AT TIME ZONE 'UTC'
FROM unnest($3::text[], $4::text[], $5::text[]) AS w(duration, window_start, reset_at)
WHERE a.entity_type = $1::text AND a.entity_id = $2::text
    AND a.budget_id = 'applied-window:' || $1::text || ':' || $2::text || ':' || w.duration
    AND a.budget_reset_at <= (w.window_start{_AS_UTC})
"""


def _stored_windows(spec: EntitySpec, source: LiteralString, start: LiteralString) -> LiteralString:
    return f"""
SELECT w.entity_id, {start}, w.spend, e.budget_limits
FROM {source} AS w
JOIN {spec.table} AS e ON {is_entity(spec, "e", "w.entity_id")}
JOIN {keys_of(spec, "k")} ON {same_keys(spec, "e", "k")}
WHERE w.entity_type = '{spec.entity_type}'
"""


def _legacy_windows(spec: EntitySpec) -> LiteralString:
    return (
        _stored_windows(
            spec, '"LiteLLM_BudgetWindowSpend"', "w.window_duration AS duration, w.window_start AS counted_until"
        )
        + " ORDER BY w.entity_id, w.window_duration FOR UPDATE OF w"
    )


def _applied_windows(spec: EntitySpec) -> LiteralString:
    prefix: Final[LiteralString] = f"'applied-window:{spec.entity_type}:' || w.entity_id || ':'"
    return (
        _stored_windows(
            spec,
            '"LiteLLM_AppliedBudget"',
            f"substr(w.budget_id, length({prefix}) + 1) AS duration, w.budget_reset_at AS counted_until",
        )
        + f" AND starts_with(w.budget_id, {prefix}) ORDER BY w.id FOR UPDATE OF w"
    )


def _moved(kind: LiteralString) -> LiteralString:
    return f"""moved AS (
    SELECT m.entity_id, m.duration, m.spend, m.window_start{_AS_UTC} AS window_start,
        m.reset_at{_AS_UTC} AS reset_at,
        'applied-window:{kind}:' || m.entity_id || ':' || m.duration AS budget_id
    FROM unnest($1::text[], $2::text[], $3::float8[], $4::text[], $5::text[])
        AS m(entity_id, duration, spend, window_start, reset_at)
)"""


def _to_applied(spec: EntitySpec) -> LiteralString:
    kind: Final = spec.entity_type
    return f"""
WITH {_moved(kind)}, taken AS (
    DELETE FROM "LiteLLM_BudgetWindowSpend" AS w USING moved
    WHERE w.entity_type = '{kind}' AND w.entity_id = moved.entity_id AND w.window_duration = moved.duration
)
INSERT INTO "LiteLLM_AppliedBudget" AS stored (id, entity_type, entity_id, budget_id, spend, budget_reset_at, updated_at)
SELECT gen_random_uuid()::text, '{kind}', entity_id, budget_id, spend, reset_at, NOW() AT TIME ZONE 'UTC' FROM moved
ON CONFLICT (entity_type, entity_id, budget_id) DO UPDATE SET
    spend = CASE
        WHEN stored.budget_reset_at > EXCLUDED.budget_reset_at THEN stored.spend
        WHEN stored.budget_reset_at = EXCLUDED.budget_reset_at THEN stored.spend + EXCLUDED.spend
        ELSE EXCLUDED.spend
    END,
    budget_reset_at = GREATEST(stored.budget_reset_at, EXCLUDED.budget_reset_at)
"""


def _to_legacy(spec: EntitySpec) -> LiteralString:
    kind: Final = spec.entity_type
    return f"""
WITH {_moved(kind)}, taken AS (
    DELETE FROM "LiteLLM_AppliedBudget" AS a USING moved
    WHERE a.entity_type = '{kind}' AND a.entity_id = moved.entity_id AND a.budget_id = moved.budget_id
)
INSERT INTO "LiteLLM_BudgetWindowSpend" AS stored (
    entity_type, entity_id, window_duration, window_start, spend, created_at, updated_at
)
SELECT '{kind}', entity_id, duration, window_start, spend, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC'
FROM moved
ON CONFLICT (entity_type, entity_id, window_duration) DO UPDATE SET
    spend = CASE
        WHEN stored.window_start > EXCLUDED.window_start THEN stored.spend
        WHEN stored.window_start = EXCLUDED.window_start THEN stored.spend + EXCLUDED.spend
        ELSE EXCLUDED.spend
    END,
    window_start = GREATEST(stored.window_start, EXCLUDED.window_start)
"""


class _StoredWindow(BaseModel):
    model_config = ConfigDict(frozen=True)

    entity_id: str
    duration: str
    counted_until: datetime | None
    spend: float
    budget_limits: object


_STORED_WINDOWS: Final[TypeAdapter[Sequence[_StoredWindow]]] = TypeAdapter(Sequence[_StoredWindow])


class WindowDatabase(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> object: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


class _OpenWindow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    budget_duration: str
    window_start: str | None = None
    reset_at: str


def _current(stored: _StoredWindow) -> tuple[datetime, datetime] | None:
    """The start and end of the window the entity row says is open, or nothing when it names neither."""
    from litellm.proxy.spend_tracking.budget_reservation import get_budget_window_start

    try:
        named: Final = TypeAdapter(Sequence[_OpenWindow]).validate_python(stored.budget_limits)
    except ValueError:
        return None
    for window in named:
        if window.budget_duration == stored.duration:
            start = get_budget_window_start(window.model_dump())
            try:
                end = datetime.fromisoformat(window.reset_at.replace("Z", "+00:00"))
            except ValueError:
                return None
            return None if start is None else (_utc(start), _utc(end))
    return None


def _counts(window: _StoredWindow, start: datetime, *, to_applied: bool) -> bool:
    counted_until: Final = window.counted_until
    if counted_until is None:
        return False
    return _utc(counted_until) >= start if to_applied else _utc(counted_until) > start


async def _move(
    database: WindowDatabase,
    key_arrays: Sequence[Sequence[str]],
    source: LiteralString,
    destination: LiteralString,
    *,
    to_applied: bool,
) -> None:
    stored: Final = _STORED_WINDOWS.validate_python(await database.query_raw(source, *key_arrays))
    moves: Final = tuple((window, current) for window in stored if (current := _current(window)) is not None)
    if moves:
        _ = await database.execute_raw(
            destination,
            [window.entity_id for window, _ in moves],
            [window.duration for window, _ in moves],
            [window.spend if _counts(window, start, to_applied=to_applied) else 0.0 for window, (start, _) in moves],
            [start.isoformat() for _, (start, _) in moves],
            [end.isoformat() for _, (_, end) in moves],
        )


async def move_window_spend(database: WindowDatabase, spec: EntitySpec, key_arrays: Sequence[Sequence[str]]) -> None:
    """Moves the window rows of a batch of entities to applied budgets, in the caller's transaction. A row whose
    entity no longer names its window stays where it is, and a row left from an earlier window moves as zero."""
    if spec in WINDOWED:
        await _move(database, key_arrays, _legacy_windows(spec), _to_applied(spec), to_applied=True)


async def return_window_spend(database: WindowDatabase, spec: EntitySpec, key_arrays: Sequence[Sequence[str]]) -> None:
    if spec in WINDOWED:
        await _move(database, key_arrays, _applied_windows(spec), _to_legacy(spec), to_applied=False)


def windows_may_be_applied() -> bool:
    """Whether a window's spend may sit on an applied budget, which stays possible after a rollback until the copy
    back ends. A worker that never left ``off`` reads and writes the window table alone."""
    return followed_state().mode != "off"
