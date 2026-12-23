"""The SQL every entity type shares, built once per type from its ``EntitySpec``."""

from functools import cache
from typing import Final

from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.entities import EntitySpec, LinkedBudget, OwnLimits, OwnOrLinked

_STATE: Final[LiteralString] = """state AS (
    SELECT COALESCE(
        (SELECT mode || ':' || phase FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'),
        'off:done'
    ) AS at
)"""
_TAKES_LIMITS: Final[LiteralString] = "('on:copying_limits', 'on:moving_spend', 'on:done')"
_TAKES_SPEND: Final[LiteralString] = "('on:moving_spend', 'on:done')"
_PARAMETERS: Final[tuple[LiteralString, ...]] = ("$1", "$2", "$3", "$4", "$5", "$6")
_NOW: Final[LiteralString] = "NOW() AT TIME ZONE 'UTC'"


def _columns(names: tuple[LiteralString, ...], prefix: LiteralString = "") -> LiteralString:
    return ", ".join(tuple(prefix + name for name in names))


def _keys(spec: EntitySpec, alias: LiteralString, first: int = 1) -> LiteralString:
    """Reads one text array per key column, starting at parameter ``first``, as rows named by the key columns."""
    arrays: Final = ", ".join(tuple(_PARAMETERS[first - 1 + at] + "::text[]" for at in range(len(spec.keys))))
    return f"unnest({arrays}) AS {alias}({_columns(spec.keys)})"


def _same(spec: EntitySpec, left: LiteralString, right: LiteralString) -> LiteralString:
    return " AND ".join(tuple(f"{left}.{key} = {right}.{key}" for key in spec.keys))


def _entity_id(spec: EntitySpec, alias: LiteralString) -> LiteralString:
    return spec.entity_id.format(a=alias)


def primary_budget(spec: EntitySpec, applied: LiteralString, entity_id: LiteralString) -> LiteralString:
    """Picks the applied budget that mirrors the entity row, the one legacy spend moves to and from."""
    linked: Final[LiteralString] = f"{applied}.id = 'legacy-link:{spec.entity_type}:' || {entity_id}"
    own: Final[LiteralString] = f"{applied}.budget_id = 'applied-own:{spec.entity_type}:' || {entity_id}"
    if isinstance(spec.limits, OwnOrLinked):
        return f"({linked} OR {own})"
    return linked if isinstance(spec.limits, LinkedBudget) else own


def _return_spend(spec: EntitySpec, source: LiteralString) -> LiteralString:
    total: Final[LiteralString] = (
        f", total_spend = e.total_spend + {source}.unrecorded_total_spend" if spec.has_total_spend else ""
    )
    return f"spend = COALESCE(e.spend, 0) + {source}.spend{total}"


def _entities(spec: EntitySpec, selected: LiteralString, joined: LiteralString = "") -> LiteralString:
    return f"""entities AS (
    SELECT {_columns(spec.keys, "e.")}, {_entity_id(spec, "e")} AS entity_id, {selected}
    FROM {spec.table} AS e
    JOIN {_keys(spec, "k")} ON {_same(spec, "e", "k")}{joined}
    CROSS JOIN state
    WHERE state.at IN {_TAKES_LIMITS}
    FOR UPDATE OF e
)"""


def _listed(names: tuple[LiteralString, ...], prefix: LiteralString = "") -> LiteralString:
    return "".join(tuple(f" {prefix}{name}," for name in names))


def _own_selected(spec: EntitySpec, own: OwnLimits, values: tuple[LiteralString, ...]) -> LiteralString:
    rule: Final = ", ".join(tuple(f"{value} AS {name}" for name, value in zip(own.rule_columns, values, strict=True)))
    return (
        f"'applied-own:{spec.entity_type}:' || {_entity_id(spec, 'e')} AS own_budget_id, {rule},"
        f"{_listed(own.progress_columns, 'e.')} ({own.limited.format(a='e')}) AS limited"
    )


def _own_steps(spec: EntitySpec, own: OwnLimits) -> LiteralString:
    """Gives each limited entity a budget rule only it uses, and takes it away, with its spend, from the rest."""
    kind: Final = spec.entity_type
    rule: Final = own.rule_columns
    progress: Final = own.progress_columns
    rule_updates: Final = ", ".join(tuple(f"{name} = EXCLUDED.{name}" for name in rule))
    progress_updates: Final = ", ".join(tuple(f"{name} = EXCLUDED.{name}" for name in progress))
    keep_progress: Final[LiteralString] = (
        f"""DO UPDATE SET
        {progress_updates}, updated_at = EXCLUDED.updated_at
    WHERE ({_columns(progress, "stored.")}) IS DISTINCT FROM ({_columns(progress, "EXCLUDED.")})"""
        if progress
        else "DO NOTHING"
    )
    return f"""own_budget AS (
    INSERT INTO "LiteLLM_BudgetTable" AS stored (
        budget_id, {_columns(rule)}, budget_reset_at, created_by, updated_by, updated_at
    )
    SELECT own_budget_id, {_columns(rule)}, TIMESTAMP '9999-12-31 00:00:00', 'applied_budgets', 'applied_budgets',
        {_NOW}
    FROM entities WHERE limited
    ON CONFLICT (budget_id) DO UPDATE SET {rule_updates}, updated_at = EXCLUDED.updated_at
    WHERE ({_columns(rule, "stored.")}) IS DISTINCT FROM ({_columns(rule, "EXCLUDED.")})
), own_applied AS (
    INSERT INTO "LiteLLM_AppliedBudget" AS stored (id, entity_type, entity_id, budget_id,{_listed(progress)} updated_at)
    SELECT gen_random_uuid()::text, '{kind}', entity_id, own_budget_id,{_listed(progress)} {_NOW}
    FROM entities WHERE limited
    ON CONFLICT (entity_type, entity_id, budget_id) {keep_progress}
), own_removed AS (
    DELETE FROM "LiteLLM_AppliedBudget" AS gone USING entities
    WHERE NOT entities.limited AND gone.entity_type = '{kind}' AND gone.entity_id = entities.entity_id
        AND gone.budget_id = entities.own_budget_id
    RETURNING gone.entity_id, gone.budget_id, gone.spend, gone.unrecorded_total_spend
), own_removed_budget AS (
    DELETE FROM "LiteLLM_BudgetTable" AS gone USING own_removed WHERE gone.budget_id = own_removed.budget_id
)"""


def _linked_steps(spec: EntitySpec) -> LiteralString:
    """Points each entity's applied budget at the shared rule its row names, and removes it when the row names
    none."""
    kind: Final = spec.entity_type
    return f"""linked_applied AS (
    INSERT INTO "LiteLLM_AppliedBudget" AS stored (id, entity_type, entity_id, budget_id, budget_reset_at, updated_at)
    SELECT 'legacy-link:{kind}:' || entities.entity_id, '{kind}', entities.entity_id, entities.linked_budget_id,
        b.budget_reset_at, {_NOW}
    FROM entities
    JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = entities.linked_budget_id
    WHERE NOT EXISTS (
        SELECT 1 FROM "LiteLLM_AppliedBudget" AS other
        WHERE other.entity_type = '{kind}' AND other.entity_id = entities.entity_id
            AND other.budget_id = entities.linked_budget_id
            AND other.id <> 'legacy-link:{kind}:' || entities.entity_id
    )
    ON CONFLICT (id) DO UPDATE SET
        budget_id = EXCLUDED.budget_id, budget_reset_at = EXCLUDED.budget_reset_at, updated_at = EXCLUDED.updated_at
    WHERE stored.budget_id <> EXCLUDED.budget_id
), linked_removed AS (
    DELETE FROM "LiteLLM_AppliedBudget" AS gone USING entities
    WHERE entities.linked_budget_id IS NULL AND gone.id = 'legacy-link:{kind}:' || entities.entity_id
    RETURNING gone.entity_id, gone.spend, gone.unrecorded_total_spend
)"""


_OWN_REMOVED: Final[LiteralString] = "SELECT entity_id, spend, unrecorded_total_spend FROM own_removed"
_LINKED_REMOVED: Final[LiteralString] = "SELECT entity_id, spend, unrecorded_total_spend FROM linked_removed"


def _own_limits(spec: EntitySpec, own: OwnLimits) -> tuple[LiteralString, LiteralString, LiteralString]:
    selected: Final = _own_selected(spec, own, tuple("e." + name for name in own.rule_columns))
    return _entities(spec, selected), _own_steps(spec, own), _OWN_REMOVED


def _own_or_linked(spec: EntitySpec, limits: OwnOrLinked) -> tuple[LiteralString, LiteralString, LiteralString]:
    """Both kinds of applied budget never exist for one entity, so the one that goes away is the only one that
    returns spend to the row, and the spend job moves it to the one that replaced it."""
    selected: Final = (
        f"{_own_selected(spec, limits.own, limits.effective)}, CASE WHEN {limits.own.limited.format(a='e')} THEN NULL"
        f" ELSE e.{limits.column} END AS linked_budget_id"
    )
    joined: Final = f"""
    LEFT JOIN "LiteLLM_BudgetTable" AS shared ON shared.budget_id = e.{limits.column}"""
    return (
        _entities(spec, selected, joined),
        f"{_own_steps(spec, limits.own)}, {_linked_steps(spec)}",
        f"{_OWN_REMOVED} UNION ALL {_LINKED_REMOVED}",
    )


def _link(limits: LinkedBudget) -> LiteralString:
    if limits.override is None or limits.override_expires_at is None:
        return f"e.{limits.column}"
    return (
        f"CASE WHEN e.{limits.override} IS NOT NULL AND (e.{limits.override_expires_at} IS NULL"
        f" OR e.{limits.override_expires_at} > {_NOW}) THEN e.{limits.override} ELSE e.{limits.column} END"
    )


def _limit_steps(spec: EntitySpec) -> tuple[LiteralString, LiteralString, LiteralString]:
    """The rows read, the applied budgets written, and the applied budgets removed, for the kind of limits a type
    has."""
    if isinstance(spec.limits, OwnOrLinked):
        return _own_or_linked(spec, spec.limits)
    if isinstance(spec.limits, LinkedBudget):
        return _entities(spec, f"{_link(spec.limits)} AS linked_budget_id"), _linked_steps(spec), _LINKED_REMOVED
    return _own_limits(spec, spec.limits)


def _is_entity(spec: EntitySpec, row: LiteralString, entity_id: LiteralString) -> LiteralString:
    """Matches an entity row to an applied budget's ``entity_id`` on the row's key columns, so the primary key
    index serves it. A two column id is taken apart the way ``compound_entity_id`` builds it."""
    if spec.compound is None:
        return f"{row}.{spec.keys[0]} = {entity_id}"
    first, second = spec.compound
    size: Final[LiteralString] = f"split_part({entity_id}, ':', 1)"
    return (
        f"{row}.{first} = substr({entity_id}, length({size}) + 2, {size}::int)"
        f" AND {row}.{second} = substr({entity_id}, length({size}) + {size}::int + 3)"
    )


@cache
def return_due_spend(spec: EntitySpec) -> LiteralString:
    """Puts the period spend of entities whose shared budget is due back on their rows, so the reset that follows
    closes the period there with the rules it already has. A cost that lands after this starts the next period."""
    kind: Final = spec.entity_type
    template: Final = spec.limits.column if isinstance(spec.limits, LinkedBudget) and spec.limits.override else None
    due: Final[LiteralString] = "b.budget_reset_at <= $1::timestamp" + (
        f""" OR EXISTS (
            SELECT 1 FROM {spec.table} AS e JOIN "LiteLLM_BudgetTable" AS clock ON clock.budget_id = e.{template}
            WHERE {_is_entity(spec, "e", "a.entity_id")} AND clock.budget_reset_at <= $1::timestamp
        )"""
        if template is not None
        else ""
    )
    return f"""
WITH due AS (
    SELECT a.id, a.entity_id, a.spend
    FROM "LiteLLM_AppliedBudget" AS a
    JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = a.budget_id
    WHERE a.entity_type = '{kind}' AND a.id = 'legacy-link:{kind}:' || a.entity_id AND a.spend <> 0
        AND ({due})
    ORDER BY a.id
    FOR UPDATE OF a
), returned AS (
    UPDATE {spec.table} AS e SET spend = COALESCE(e.spend, 0) + due.spend
    FROM due
    WHERE {_is_entity(spec, "e", "due.entity_id")}
    RETURNING due.id
)
UPDATE "LiteLLM_AppliedBudget" AS a SET spend = 0 FROM returned WHERE a.id = returned.id
"""


def _window_rules(spec: EntitySpec) -> LiteralString:
    """The steps of ``apply_limits`` that keep one budget rule per window and drop those of windows that are gone,
    with their applied budgets. A limit that is not a number becomes no limit, so a bad row never fails an edit."""
    prefix: Final[LiteralString] = f"'applied-window:{spec.entity_type}:' || entities.entity_id || ':'"
    return f"""windows AS (
    SELECT DISTINCT ON (budget_id) {prefix} || (w.value ->> 'budget_duration') AS budget_id,
        w.value ->> 'budget_duration' AS budget_duration,
        CASE WHEN jsonb_typeof(w.value -> 'max_budget') = 'number' THEN (w.value ->> 'max_budget')::float8 END
            AS max_budget
    FROM entities
    JOIN {spec.table} AS e ON {_is_entity(spec, "e", "entities.entity_id")}
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE WHEN jsonb_typeof(e.budget_limits) = 'array' THEN e.budget_limits ELSE '[]'::jsonb END
    ) AS w(value)
    WHERE jsonb_typeof(w.value) = 'object' AND w.value ->> 'budget_duration' IS NOT NULL
    ORDER BY budget_id
), window_rule AS (
    INSERT INTO "LiteLLM_BudgetTable" AS stored (
        budget_id, max_budget, budget_duration, budget_reset_at, created_by, updated_by, updated_at
    )
    SELECT budget_id, max_budget, budget_duration, TIMESTAMP '9999-12-31 00:00:00', 'applied_budgets',
        'applied_budgets', NOW() AT TIME ZONE 'UTC'
    FROM windows
    ON CONFLICT (budget_id) DO UPDATE SET max_budget = EXCLUDED.max_budget, updated_at = EXCLUDED.updated_at
    WHERE stored.max_budget IS DISTINCT FROM EXCLUDED.max_budget
), window_rule_removed AS (
    DELETE FROM "LiteLLM_BudgetTable" AS gone USING entities
    WHERE starts_with(gone.budget_id, {prefix})
        AND NOT EXISTS (SELECT 1 FROM windows WHERE windows.budget_id = gone.budget_id)
), window_removed AS (
    DELETE FROM "LiteLLM_AppliedBudget" AS gone USING entities
    WHERE gone.entity_type = '{spec.entity_type}' AND gone.entity_id = entities.entity_id
        AND starts_with(gone.budget_id, {prefix})
        AND NOT EXISTS (SELECT 1 FROM windows WHERE windows.budget_id = gone.budget_id)
)"""


@cache
def apply_limits(spec: EntitySpec) -> LiteralString:
    """Runs after an entity's legacy limits were written, on the same connection, and reads the stored state itself.
    Rerunning it changes nothing. An applied budget that goes away hands its spend back to the entity row, so no
    cost is dropped with it."""
    entities, steps, removed = _limit_steps(spec)
    windows: Final[LiteralString] = f", {_window_rules(spec)}" if spec.has_windows else ""
    return f"""
WITH {_STATE}, {entities}, {steps}{windows}, removed AS (
    {removed}
), returned_spend AS (
    UPDATE {spec.table} AS e
    SET {_return_spend(spec, "removed")}
    FROM removed
    JOIN entities AS k ON k.entity_id = removed.entity_id
    WHERE {_same(spec, "e", "k")} AND (removed.spend <> 0 OR removed.unrecorded_total_spend <> 0)
)
SELECT {_columns(spec.keys)} FROM entities
"""


@cache
def add_spend(spec: EntitySpec, legacy_extra: LiteralString = "") -> LiteralString:
    """An entity with applied budgets has the cost added to each of them and to nothing on its own row. Its lifetime
    spend waits on the first applied budget until ``record_total_spend`` moves it. Any other entity gets the legacy
    write. Rows lock in id order, as every other flush does. The cost array follows the key arrays."""
    kind: Final = spec.entity_type
    cost: Final = _PARAMETERS[len(spec.keys)]
    arrays: Final = ", ".join(tuple(_PARAMETERS[at] + "::text[]" for at in range(len(spec.keys))))
    unrecorded: Final[LiteralString] = (
        """,
        unrecorded_total_spend = a.unrecorded_total_spend
            + CASE WHEN a.id = first_budget.id THEN costs.cost ELSE 0 END"""
        if spec.has_total_spend
        else ""
    )
    lifetime: Final[LiteralString] = (
        "GREATEST(e.total_spend, COALESCE(e.spend, 0))" if spec.total_spend_starts_at_spend else "e.total_spend"
    )
    total: Final[LiteralString] = f", total_spend = {lifetime} + costs.cost" if spec.has_total_spend else ""
    return f"""
WITH {_STATE}, costs AS (
    SELECT {_columns(spec.keys, "c.")}, {_entity_id(spec, "c")} AS entity_id, c.cost
    FROM unnest({arrays}, {cost}::float8[]) AS c({_columns(spec.keys)}, cost)
), budgets AS (
    SELECT a.id, a.entity_id
    FROM "LiteLLM_AppliedBudget" AS a
    JOIN costs ON costs.entity_id = a.entity_id
    CROSS JOIN state
    WHERE state.at IN {_TAKES_SPEND} AND a.entity_type = '{kind}'
        AND NOT starts_with(a.budget_id, 'applied-window:')
    ORDER BY a.entity_id, a.id
    FOR UPDATE OF a
), first_budget AS (
    SELECT entity_id, MIN(id) AS id FROM budgets GROUP BY entity_id
), applied AS (
    UPDATE "LiteLLM_AppliedBudget" AS a
    SET spend = a.spend + costs.cost{unrecorded}
    FROM budgets
    JOIN costs ON costs.entity_id = budgets.entity_id
    JOIN first_budget ON first_budget.entity_id = budgets.entity_id
    WHERE a.id = budgets.id
), entities AS (
    SELECT {_columns(spec.keys, "e.")}, costs.cost
    FROM {spec.table} AS e
    JOIN costs ON {_same(spec, "e", "costs")}
    WHERE NOT EXISTS (SELECT 1 FROM first_budget WHERE first_budget.entity_id = costs.entity_id)
    ORDER BY {_columns(spec.keys, "e.")}
    FOR UPDATE OF e
)
UPDATE {spec.table} AS e
SET spend = COALESCE(e.spend, 0) + costs.cost{total}{legacy_extra}
FROM entities AS costs
WHERE {_same(spec, "e", "costs")}
"""


@cache
def record_total_spend(spec: EntitySpec) -> LiteralString:
    kind: Final = spec.entity_type
    return f"""
WITH due AS (
    SELECT a.id, a.entity_id, a.unrecorded_total_spend AS amount
    FROM "LiteLLM_AppliedBudget" AS a
    WHERE a.entity_type = '{kind}' AND a.unrecorded_total_spend <> 0
    ORDER BY a.id
    LIMIT $1::int
    FOR UPDATE OF a SKIP LOCKED
), cleared AS (
    UPDATE "LiteLLM_AppliedBudget" AS a SET unrecorded_total_spend = 0 FROM due WHERE a.id = due.id
)
UPDATE {spec.table} AS e
SET total_spend = e.total_spend + moved.amount
FROM (SELECT entity_id, SUM(amount) AS amount FROM due GROUP BY entity_id) AS moved
WHERE {_is_entity(spec, "e", "moved.entity_id")}
"""


@cache
def delete_orphans(spec: EntitySpec) -> LiteralString:
    """Drops applied budgets whose entity row is gone, which covers every delete path that no foreign key does."""
    kind: Final = spec.entity_type
    return f"""
WITH gone AS (
    DELETE FROM "LiteLLM_AppliedBudget" AS a
    WHERE a.id IN (
        SELECT orphan.id FROM "LiteLLM_AppliedBudget" AS orphan
        WHERE orphan.entity_type = '{kind}'
            AND NOT EXISTS (SELECT 1 FROM {spec.table} AS e WHERE {_is_entity(spec, "e", "orphan.entity_id")})
        ORDER BY orphan.id
        LIMIT $1::int
        FOR UPDATE OF orphan SKIP LOCKED
    )
    RETURNING a.budget_id
)
DELETE FROM "LiteLLM_BudgetTable" AS b USING gone
WHERE b.budget_id = gone.budget_id AND (b.budget_id LIKE 'applied-own:{kind}:%' OR b.budget_id LIKE 'applied-window:{kind}:%')
"""


@cache
def period_spend(spec: EntitySpec) -> LiteralString:
    """One statement, so a spend move between the two tables is never seen half done."""
    kind: Final = spec.entity_type
    return f"""
SELECT {_entity_id(spec, "e")} AS entity_id, COALESCE(e.spend, 0) + COALESCE(a.spend, 0) AS spend
FROM {spec.table} AS e
JOIN {_keys(spec, "k")} ON {_same(spec, "e", "k")}
LEFT JOIN "LiteLLM_AppliedBudget" AS a
    ON a.entity_type = '{kind}' AND a.entity_id = {_entity_id(spec, "e")}
   AND {primary_budget(spec, "a", _entity_id(spec, "e"))}
"""


@cache
def set_spend(spec: EntitySpec) -> LiteralString:
    """Sets what each entity has spent this period. An entity with applied budgets carries the amount on each of
    them and nothing on its own row. Rows lock in the order ``add_spend`` takes them. The amount follows the key
    arrays."""
    kind: Final = spec.entity_type
    amount: Final = _PARAMETERS[len(spec.keys)]
    return f"""
WITH targets AS (
    SELECT {_columns(spec.keys, "k.")}, {_entity_id(spec, "k")} AS entity_id
    FROM {_keys(spec, "k")}
), budgets AS (
    SELECT a.id, a.entity_id
    FROM "LiteLLM_AppliedBudget" AS a
    JOIN targets ON targets.entity_id = a.entity_id
    WHERE a.entity_type = '{kind}' AND NOT starts_with(a.budget_id, 'applied-window:')
    ORDER BY a.entity_id, a.id
    FOR UPDATE OF a
), applied AS (
    UPDATE "LiteLLM_AppliedBudget" AS a
    SET spend = {amount}::float8
    FROM budgets
    WHERE a.id = budgets.id
), entities AS (
    SELECT {_columns(spec.keys, "e.")},
        EXISTS (SELECT 1 FROM budgets WHERE budgets.entity_id = targets.entity_id) AS has_budget
    FROM {spec.table} AS e
    JOIN targets ON {_same(spec, "e", "targets")}
    ORDER BY {_columns(spec.keys, "e.")}
    FOR UPDATE OF e
)
UPDATE {spec.table} AS e
SET spend = CASE WHEN entities.has_budget THEN 0 ELSE {amount}::float8 END
FROM entities
WHERE {_same(spec, "e", "entities")}
"""


def zero_applied_spend(kinds: tuple[LiteralString, ...]) -> LiteralString:
    """Clears the period spend of every applied budget of the given entity types, leaving their windows alone."""
    listed: Final = ", ".join(tuple(f"'{kind}'" for kind in kinds))
    return f"""
UPDATE "LiteLLM_AppliedBudget" AS a
SET spend = 0
FROM (
    SELECT id FROM "LiteLLM_AppliedBudget"
    WHERE entity_type IN ({listed}) AND NOT starts_with(budget_id, 'applied-window:')
    ORDER BY id
    FOR UPDATE
) AS locked
WHERE a.id = locked.id
"""


@cache
def batch_after(spec: EntitySpec) -> LiteralString:
    """The next entities in primary key order. The cursor's key values follow the batch size."""
    after: Final = ", ".join(tuple(_PARAMETERS[at + 1] + "::text" for at in range(len(spec.keys))))
    ordered: Final = ", ".join(tuple(f'{key} COLLATE "C"' for key in spec.keys))
    return f"""
SELECT {_columns(spec.keys)} FROM {spec.table}
WHERE $2::text IS NULL OR ({ordered}) > ({after})
ORDER BY {ordered}
LIMIT $1::int
"""


@cache
def move_spend(spec: EntitySpec) -> LiteralString:
    """The amounts come from the locked rows, never from a second read, so a cost that lands meanwhile is not lost."""
    kind: Final = spec.entity_type
    return f"""
WITH batch AS (
    SELECT {_columns(spec.keys, "e.")}, {_entity_id(spec, "e")} AS entity_id, COALESCE(e.spend, 0) AS spend
    FROM {spec.table} AS e
    JOIN {_keys(spec, "k")} ON {_same(spec, "e", "k")}
    ORDER BY {_columns(spec.keys, "e.")}
    FOR UPDATE OF e
), moved AS (
    UPDATE "LiteLLM_AppliedBudget" AS a
    SET spend = a.spend + batch.spend
    FROM batch
    WHERE batch.spend <> 0 AND a.entity_type = '{kind}' AND a.entity_id = batch.entity_id
        AND {primary_budget(spec, "a", "batch.entity_id")}
    RETURNING a.entity_id
)
UPDATE {spec.table} AS e SET spend = 0
FROM moved
JOIN batch AS k ON k.entity_id = moved.entity_id
WHERE {_same(spec, "e", "k")}
"""


@cache
def return_spend(spec: EntitySpec) -> LiteralString:
    kind: Final = spec.entity_type
    return f"""
WITH keyed AS (
    SELECT {_columns(spec.keys, "k.")}, {_entity_id(spec, "k")} AS entity_id FROM {_keys(spec, "k")}
), batch AS (
    SELECT a.id, a.entity_id, a.unrecorded_total_spend,
        ({primary_budget(spec, "a", "a.entity_id")}) AS is_primary,
        CASE WHEN {primary_budget(spec, "a", "a.entity_id")} THEN a.spend ELSE 0 END AS spend
    FROM "LiteLLM_AppliedBudget" AS a
    JOIN keyed ON keyed.entity_id = a.entity_id
    WHERE a.entity_type = '{kind}'
    ORDER BY a.id
    FOR UPDATE OF a
), returned AS (
    UPDATE {spec.table} AS e
    SET {_return_spend(spec, "totals")}
    FROM (
        SELECT entity_id, SUM(spend) AS spend, SUM(unrecorded_total_spend) AS unrecorded_total_spend
        FROM batch GROUP BY entity_id
    ) AS totals
    JOIN keyed AS k ON k.entity_id = totals.entity_id
    WHERE {_same(spec, "e", "k")}
    RETURNING k.entity_id
)
UPDATE "LiteLLM_AppliedBudget" AS a
SET spend = CASE WHEN batch.is_primary THEN 0 ELSE a.spend END, unrecorded_total_spend = 0,
    is_out_of_sync_with_legacy = FALSE
FROM batch
JOIN returned ON returned.entity_id = batch.entity_id
WHERE a.id = batch.id
"""


STATE: Final = _STATE
TAKES_SPEND: Final = _TAKES_SPEND
is_entity: Final = _is_entity
keys_of: Final = _keys
same_keys: Final = _same
