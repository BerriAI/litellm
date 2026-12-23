"""The one place a limit edit reaches an applied budget, and the one place an entity's applied budgets are deleted."""

from collections.abc import Sequence
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.entities import KEY_HAS_OWN_LIMIT, USER, EntitySpec, EntityType
from litellm.proxy.applied_budgets.state import routing
from litellm.proxy.applied_budgets.statements import apply_limits
from litellm.proxy.applied_budgets.store import followed_state

APPLY_USER_LIMITS_SQL: Final = apply_limits(USER)

DELETE_APPLIED_BUDGETS_SQL: Final[LiteralString] = """
WITH gone AS (
    DELETE FROM "LiteLLM_AppliedBudget" WHERE entity_type = $1 AND entity_id = ANY($2::text[]) RETURNING budget_id
)
DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id IN (SELECT budget_id FROM gone) AND (budget_id LIKE 'applied-own:%' OR budget_id LIKE 'applied-window:%')
"""


class LimitsDatabase(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> object: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class _UserId(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str


_USER_IDS: Final[TypeAdapter[Sequence[_UserId]]] = TypeAdapter(Sequence[_UserId])


async def apply_user_limits(database: LimitsDatabase, user_ids: Sequence[str]) -> Sequence[str]:
    """Copies the limits ``user_ids`` hold onto their applied budgets when the stored state takes limit edits there.

    ``database`` is the caller's transaction when it has one, so the edit and its copy commit together. Returns the
    users whose applied budget changed, whose cached rows the caller evicts once that transaction has committed.
    """
    if not user_ids or "applied" not in routing(followed_state()).write_limits:
        return ()
    rows: Final = _USER_IDS.validate_python(await database.query_raw(APPLY_USER_LIMITS_SQL, sorted(set(user_ids))))
    return tuple(row.user_id for row in rows)


async def apply_entity_limits(database: LimitsDatabase, spec: EntitySpec, keys: Sequence[tuple[str, ...]]) -> None:
    """``apply_user_limits`` for any entity type, whose callers evict nothing because the entity rows they cache
    still hold the limits."""
    if keys and "applied" in routing(followed_state()).write_limits:
        ordered: Final = sorted(set(keys))
        _ = await database.query_raw(
            apply_limits(spec), *[[key[at] for key in ordered] for at in range(len(spec.keys))]
        )


async def delete_applied_budgets(database: LimitsDatabase, entity_type: EntityType, entity_ids: Sequence[str]) -> None:
    """Drops every applied budget of deleted entities, which no foreign key does for them."""
    if entity_ids and followed_state().mode != "off":
        _ = await database.execute_raw(DELETE_APPLIED_BUDGETS_SQL, entity_type, list(entity_ids))


OVERLAPPING_KEYS_SQL: Final[LiteralString] = f"""
SELECT e.token, e.key_alias, e.budget_id
FROM "LiteLLM_VerificationToken" AS e
WHERE e.budget_id IS NOT NULL AND ({KEY_HAS_OWN_LIMIT.format(a="e")}) AND e.token > $1::text
ORDER BY e.token
LIMIT $2::int
"""


class OverlappingKey(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str
    key_alias: str | None
    budget_id: str


_OVERLAPPING_KEYS: Final[TypeAdapter[tuple[OverlappingKey, ...]]] = TypeAdapter(tuple[OverlappingKey, ...])


async def overlapping_keys(database: LimitsDatabase, after: str, limit: int) -> tuple[OverlappingKey, ...]:
    """Keys that hold a limit of their own and also name a shared budget rule, in token order after ``after``.
    Each one is charged on a rule only it uses, so an edit to the shared rule's budget does not reach it."""
    return _OVERLAPPING_KEYS.validate_python(await database.query_raw(OVERLAPPING_KEYS_SQL, after, limit))
