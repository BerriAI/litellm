"""Where a flushed cost lands, decided by the stored state inside the flush's own transaction."""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Final, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString, Self

from litellm.proxy.applied_budgets.entities import LINKED, MIGRATED, ORGANIZATION, USER, EntitySpec
from litellm.proxy.applied_budgets.statements import (
    add_spend,
    apply_limits,
    delete_orphans,
    period_spend,
    record_total_spend,
    return_due_spend,
    set_spend,
    zero_applied_spend,
)
from litellm.proxy.applied_budgets.store import followed_state

TOTAL_SPEND_INTERVAL_SECONDS: Final = 600
TOTAL_SPEND_BATCH_SIZE: Final = 500

USER_SPEND_SQL: Final = add_spend(USER)


class _EntitySpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    entity_id: str
    spend: float


_ENTITY_SPEND: Final[TypeAdapter[Sequence[_EntitySpend]]] = TypeAdapter(Sequence[_EntitySpend])


class SpendReader(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> object: ...


class SpendBatch(Protocol):
    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


class SpendDatabase(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


def flush_decides_destination() -> bool:
    """Whether this worker lets the flush statement pick the side. A worker that follows ``off`` writes as before."""
    return followed_state().mode != "off"


def add_user_spend(batch: SpendBatch, costs: Mapping[str, float]) -> None:
    user_ids: Final = sorted(costs)
    batch.execute_raw(USER_SPEND_SQL, user_ids, [float(costs[user_id]) for user_id in user_ids])


def add_linked_spend(batch: SpendBatch, spec: EntitySpec, costs: Sequence[tuple[tuple[str, ...], float]]) -> None:
    """Adds each cost to the entity named by its key values, given in the order of ``spec.keys``. Its applied
    budget is brought up to date first, in the same transaction, so an entity whose limits were written by a path
    that skipped the copy is still charged on the side the stored state names without waiting for the job."""
    ordered: Final = sorted(costs)
    key_arrays: Final = [[keys[at] for keys, _cost in ordered] for at in range(len(spec.keys))]
    batch.execute_raw(apply_limits(spec), *key_arrays)
    batch.execute_raw(add_spend(spec), *key_arrays, [float(cost) for _keys, cost in ordered])


async def record_total_spends(database: SpendDatabase) -> int:
    """Moves waiting lifetime spend onto entity rows in batches. Returns how many entity rows it raised."""
    if not flush_decides_destination():
        return 0
    recorded = 0  # rebind-ok: counts across batches
    for spec in MIGRATED:
        while spec.has_total_spend and (
            moved := await database.execute_raw(record_total_spend(spec), TOTAL_SPEND_BATCH_SIZE)
        ):
            recorded += moved
        _ = await database.execute_raw(delete_orphans(spec), TOTAL_SPEND_BATCH_SIZE)
    return recorded


async def return_spend_of_due_budgets(database: SpendDatabase, now: datetime) -> None:
    """Runs before the shared budget reset, which only knows the entity rows."""
    if not flush_decides_destination():
        return
    for spec in LINKED:
        _ = await database.execute_raw(return_due_spend(spec), now)


async def charge_linked(
    transaction: SpendDatabase, spec: EntitySpec, costs: Sequence[tuple[tuple[str, ...], float]]
) -> None:
    """``add_linked_spend`` for a caller that runs its statements one by one inside its own transaction."""
    ordered: Final = sorted(costs)
    key_arrays: Final = [[keys[at] for keys, _cost in ordered] for at in range(len(spec.keys))]
    _ = await transaction.execute_raw(apply_limits(spec), *key_arrays)
    _ = await transaction.execute_raw(add_spend(spec), *key_arrays, [float(cost) for _keys, cost in ordered])


async def entity_period_spend(
    database: SpendReader, spec: EntitySpec, keys: Sequence[tuple[str, ...]]
) -> Mapping[str, float]:
    """What each entity has spent this period on both sides together, by the id its applied budgets carry. Empty
    while this worker follows ``off``."""
    if not keys or not flush_decides_destination():
        return {}
    key_arrays: Final = [[entity[at] for entity in keys] for at in range(len(spec.keys))]
    rows: Final = _ENTITY_SPEND.validate_python(await database.query_raw(period_spend(spec), *key_arrays))
    return {row.entity_id: row.spend for row in rows}


async def user_period_spend(database: SpendReader, user_ids: Sequence[str]) -> Mapping[str, float]:
    return await entity_period_spend(database, USER, [(user_id,) for user_id in user_ids])


class _Copyable(Protocol):
    def model_copy(self, *, update: Mapping[str, object]) -> Self: ...


_Row = TypeVar("_Row", bound=_Copyable)


async def rows_with_period_spend(
    database: SpendReader, spec: EntitySpec, rows: Sequence[_Row], key_of: Callable[[_Row], str]
) -> Sequence[_Row]:
    """The same rows showing what each entity spent this period on both sides together. For entities with one key."""
    spend: Final = await entity_period_spend(database, spec, [(key_of(row),) for row in rows])
    return [row.model_copy(update={"spend": spend[key_of(row)]}) if key_of(row) in spend else row for row in rows]


async def set_period_spend(database: SpendDatabase, spec: EntitySpec, keys: tuple[str, ...], amount: float) -> None:
    """Sets what the entity has spent this period on whichever side holds it. Nothing while this worker follows
    ``off``, where the caller's own write to the entity row is the whole change."""
    if flush_decides_destination():
        _ = await database.execute_raw(set_spend(spec), *([key] for key in keys), float(amount))


ZERO_KEY_AND_TEAM_SPEND_SQL: Final = zero_applied_spend(("key", "team"))


class _HasSpend(Protocol):
    organization_id: str
    spend: float

    def model_copy(self, *, update: Mapping[str, object]) -> Self: ...


_Organization = TypeVar("_Organization", bound=_HasSpend)


async def organizations_with_period_spend(
    database: SpendReader, organizations: Sequence[_Organization]
) -> Sequence[_Organization]:
    """The same rows showing what each organization spent this period on both sides together."""
    spend: Final = await entity_period_spend(
        database, ORGANIZATION, [(organization.organization_id,) for organization in organizations]
    )
    return [
        organization.model_copy(update={"spend": spend[organization.organization_id]})
        if organization.organization_id in spend
        else organization
        for organization in organizations
    ]
