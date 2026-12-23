import json
from dataclasses import dataclass, field
from typing import Final

import pytest

from litellm.proxy.applied_budgets.entities import KEY, EntitySpec
from litellm.proxy.applied_budgets.spend import add_linked_spend, add_user_spend, charge_linked

WHOLE_NUMBER_COSTS: Final = (0, 2, 0.5)


@dataclass(slots=True)
class RecordingBatch:
    parameters: list[tuple[object, ...]] = field(default_factory=list)  # mutable-ok: collects what a flush sends

    def execute_raw(self, query: str, *args: object) -> None:
        self.parameters.append(args)


@dataclass(slots=True)
class RecordingTransaction:
    parameters: list[tuple[object, ...]] = field(default_factory=list)  # mutable-ok: collects what a flush sends

    async def execute_raw(self, query: str, *args: object) -> int:
        self.parameters.append(args)
        return 0


def _sent_costs(parameters: list[tuple[object, ...]]) -> str:
    return json.dumps(parameters[-1][-1])


def _keyed(spec: EntitySpec) -> list[tuple[tuple[str, ...], float]]:
    return [((f"entity-{at}",) * len(spec.keys), cost) for at, cost in enumerate(WHOLE_NUMBER_COSTS)]


def test_a_flush_sends_whole_number_costs_as_floats_so_the_cost_array_keeps_one_wire_type() -> None:
    """Prisma types a raw array from the first batch a connection sees, and Postgres then refuses a later
    fractional batch on an array first sent as integers, which drops that whole flush."""
    batch: Final = RecordingBatch()
    add_linked_spend(batch, KEY, _keyed(KEY))
    assert _sent_costs(batch.parameters) == "[0.0, 2.0, 0.5]"
    add_user_spend(batch, {f"user-{at}": cost for at, cost in enumerate(WHOLE_NUMBER_COSTS)})
    assert _sent_costs(batch.parameters) == "[0.0, 2.0, 0.5]"


@pytest.mark.asyncio
async def test_a_charge_inside_a_transaction_sends_whole_number_costs_as_floats() -> None:
    transaction: Final = RecordingTransaction()
    await charge_linked(transaction, KEY, _keyed(KEY))
    assert _sent_costs(transaction.parameters) == "[0.0, 2.0, 0.5]"
