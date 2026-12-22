import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Final

import pytest

import litellm
from litellm.proxy.management_helpers.customer_hierarchy import BUDGET_REFERENCE_FIELDS
from litellm.proxy.management_helpers.shared_budgets import (
    _BUDGET_REFERENCE_SQL,
    customer_budget_holder,
    held_budget_id_to_edit,
)

_SCHEMA: Final = Path(litellm.__file__).parent / "proxy" / "schema.prisma"


class _Budgets:
    """The budget table, the one customer under edit, and which budgets something else uses."""

    def __init__(self, rows: Mapping[str, Mapping[str, object]], linked: str, used_by_others: frozenset[str]) -> None:
        self.rows: Final = {budget_id: {"budget_id": budget_id, **row} for budget_id, row in rows.items()}
        self.linked = linked
        self.used_by_others: Final = used_by_others
        self.transactions = 0
        self.litellm_budgettable: Final = self
        self.writer_db: Final = self

    def tx(self) -> "nullcontext[_Budgets]":
        self.transactions += 1
        return nullcontext(self)

    async def query_raw(self, query: str, *args: str) -> Sequence[Mapping[str, object]]:
        if "FOR UPDATE" in query:
            return [{"budget_id": self.linked}]
        return [{"referenced": args[0] in self.used_by_others}]

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        row: Final = self.rows.get(where["budget_id"])
        return None if row is None else SimpleNamespace(model_dump=lambda: dict(row))

    async def create(self, data: Mapping[str, object]) -> SimpleNamespace:
        budget_id: Final = f"copy-{len(self.rows)}"
        self.rows[budget_id] = {"budget_id": budget_id, **data}
        self.linked = budget_id
        return SimpleNamespace(budget_id=budget_id)

    async def edit(self, budget_id: str, changes: Mapping[str, object]) -> str:
        """What an update endpoint does: pick the row to write, then write it."""
        own: Final = await held_budget_id_to_edit(
            self, customer_budget_holder("customer", self.linked), budget_id, changes, "admin"
        )
        self.rows[own] = {**self.rows[own], **changes}
        return own


def test_every_reference_to_a_budget_in_the_schema_is_checked() -> None:
    declared: Final = {
        (model, column)
        for model, body in re.findall(r"^model (\w+) \{(.*?)^\}", _SCHEMA.read_text(), re.MULTILINE | re.DOTALL)
        for column in re.findall(r"fields: \[(\w+)\], references: \[budget_id\]", body)
    }
    checked: Final = {
        (match["table"], match["column"])
        for sql in _BUDGET_REFERENCE_SQL.values()
        if (match := re.search(r'FROM "(?P<table>\w+)" WHERE (?P<column>\w+) >?= \$1', sql))
    }

    assert checked == declared
    assert _BUDGET_REFERENCE_SQL.keys() == set(BUDGET_REFERENCE_FIELDS)


@pytest.mark.asyncio
async def test_a_budget_only_the_holder_uses_is_edited_in_place_without_a_transaction() -> None:
    budgets: Final = _Budgets({"own": {"max_budget": 1}}, linked="own", used_by_others=frozenset())

    assert await budgets.edit("own", {"max_budget": 2}) == "own"
    assert budgets.transactions == 0


@pytest.mark.asyncio
async def test_naming_a_shared_budget_with_the_same_limits_again_reuses_the_first_copy() -> None:
    limits: Final = {"max_budget": 1, "rpm_limit": 7, "model_max_budget": {"gpt-4o": {"budget_limit": 1}}}
    budgets: Final = _Budgets({"tier": limits}, linked="tier", used_by_others=frozenset({"tier"}))

    first: Final = await budgets.edit("tier", {"max_budget": 50})
    assert first != "tier"
    assert [await budgets.edit("tier", {"max_budget": 50}) for _ in range(3)] == [first] * 3
    assert budgets.rows.keys() == {"tier", first}
    assert budgets.rows["tier"]["max_budget"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "used_by_others"),
    [
        pytest.param({"max_budget": 50, "rpm_limit": 9}, frozenset({"tier"}), id="another-limit-differs"),
        pytest.param({"max_budget": 50, "rpm_limit": 7}, frozenset({"tier", "stored"}), id="others-use-the-equal-row"),
    ],
)
async def test_naming_a_shared_budget_copies_it_when_the_stored_row_is_not_the_holders_copy(
    stored: Mapping[str, object], used_by_others: frozenset[str]
) -> None:
    budgets: Final = _Budgets(
        {"tier": {"max_budget": 1, "rpm_limit": 7}, "stored": stored}, linked="stored", used_by_others=used_by_others
    )

    own: Final = await budgets.edit("tier", {"max_budget": 50})

    assert own not in {"tier", "stored"}
    assert (budgets.rows[own]["max_budget"], budgets.rows[own]["rpm_limit"]) == (50, 7)
    assert budgets.rows["stored"] == {"budget_id": "stored", **stored}
