"""Where a flushed cost lands, decided by the stored state inside the flush's own transaction."""

from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.entities import USER
from litellm.proxy.applied_budgets.statements import add_spend, period_spend, record_total_spend
from litellm.proxy.applied_budgets.store import followed_state

TOTAL_SPEND_INTERVAL_SECONDS: Final = 600
TOTAL_SPEND_BATCH_SIZE: Final = 500

USER_SPEND_SQL: Final = add_spend(USER)
RECORD_USER_TOTAL_SPEND_SQL: Final = record_total_spend(USER)
USER_PERIOD_SPEND_SQL: Final = period_spend(USER)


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
    batch.execute_raw(USER_SPEND_SQL, user_ids, [costs[user_id] for user_id in user_ids])


async def record_user_total_spend(database: SpendDatabase) -> int:
    """Moves waiting lifetime spend onto user rows in batches. Returns how many user rows it raised."""
    if not flush_decides_destination():
        return 0
    recorded = 0  # rebind-ok: counts across batches
    while moved := await database.execute_raw(RECORD_USER_TOTAL_SPEND_SQL, TOTAL_SPEND_BATCH_SIZE):
        recorded += moved
    return recorded


async def user_period_spend(database: SpendReader, user_ids: Sequence[str]) -> Mapping[str, float]:
    """What each user has spent this period on both sides together. Empty while this worker follows ``off``."""
    if not user_ids or not flush_decides_destination():
        return {}
    rows: Final = _ENTITY_SPEND.validate_python(await database.query_raw(USER_PERIOD_SPEND_SQL, list(user_ids)))
    return {row.entity_id: row.spend for row in rows}
