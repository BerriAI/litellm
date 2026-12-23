import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Final

import psycopg
import pytest
from psycopg.rows import dict_row

from litellm.proxy.applied_budgets.limits import apply_user_limits, delete_applied_budgets
from litellm.proxy.applied_budgets.store import follow_state

OWN_BUDGET: Final = """
SELECT b.max_budget, b.tpm_limit, b.budget_duration, a.spend, a.budget_reset_at::text AS resets,
    b.budget_reset_at::text AS rule_resets
FROM "LiteLLM_AppliedBudget" AS a JOIN "LiteLLM_BudgetTable" AS b USING (budget_id)
WHERE a.entity_type = 'user' AND a.entity_id = %s
"""


def _psycopg(query: str) -> str:
    return re.sub(r"\$\d+", "%s", query.replace("%", "%%"))


@dataclass(frozen=True, slots=True)
class Database:
    connection: psycopg.AsyncConnection[dict[str, object]]

    async def query_raw(self, query: str, *args: object) -> object:
        cursor: Final = await self.connection.execute(_psycopg(query), args)  # pyright: ignore[reportArgumentType]  # the product SQL is a constant
        return await cursor.fetchall()

    async def execute_raw(self, query: str, *args: object) -> int:
        cursor: Final = await self.connection.execute(_psycopg(query), args)  # pyright: ignore[reportArgumentType]  # the product SQL is a constant
        return cursor.rowcount

    async def rows(self, query: str, *args: object) -> list[dict[str, object]]:
        cursor: Final = await self.connection.execute(query, args)  # pyright: ignore[reportArgumentType]  # test SQL
        return await cursor.fetchall()

    async def enter(self, mode: str, phase: str) -> None:
        _ = await self.connection.execute(
            'INSERT INTO "LiteLLM_AppliedBudgetMigration" (id, mode, phase, updated_at) '
            "VALUES ('applied_budgets', %s, %s, NOW()) "
            "ON CONFLICT (id) DO UPDATE SET mode = EXCLUDED.mode, phase = EXCLUDED.phase",
            (mode, phase),
        )
        _ = await follow_state(self)

    async def user(self, user_id: str, **columns: object) -> None:
        names: Final = "".join(f", {name}" for name in columns)
        _ = await self.connection.execute(
            f'INSERT INTO "LiteLLM_UserTable" (user_id{names}) VALUES (%s{", %s" * len(columns)})',  # noqa: S608  # pyright: ignore[reportArgumentType]  # column names are test literals
            (user_id, *columns.values()),
        )


@pytest.fixture
async def database() -> AsyncIterator[Database]:
    async with (
        await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as connection,
        connection.transaction(force_rollback=True),
    ):
        yield Database(connection)


@pytest.mark.parametrize(
    ("mode", "phase", "copied"),
    [
        ("off", "done", False),
        ("on", "copying_limits", True),
        ("on", "moving_spend", True),
        ("on", "done", True),
        ("rolled_back", "copying_back", False),
        ("rolled_back", "done", False),
    ],
)
async def test_a_limit_edit_reaches_the_applied_budget_only_while_on(
    database: Database, mode: str, phase: str, copied: bool
) -> None:
    await database.enter(mode, phase)
    await database.user("limits-a", max_budget=10.0, tpm_limit=7, budget_duration="30d", budget_reset_at="2027-01-01")

    changed: Final = await apply_user_limits(database, ("limits-a",))

    expected: Final = {
        "max_budget": 10.0,
        "tpm_limit": 7,
        "budget_duration": "30d",
        "spend": 0.0,
        "resets": "2027-01-01 00:00:00",
        "rule_resets": "9999-12-31 00:00:00",
    }
    assert (changed, await database.rows(OWN_BUDGET, "limits-a")) == (
        ("limits-a",) if copied else (),
        [expected] if copied else [],
    )


async def test_a_repeated_edit_keeps_the_spend_and_the_reset_time_of_the_running_period(database: Database) -> None:
    await database.enter("on", "done")
    await database.user("limits-b", max_budget=10.0, budget_duration="30d", budget_reset_at="2027-01-01")
    _ = await apply_user_limits(database, ("limits-b",))
    _ = await database.connection.execute(
        'UPDATE "LiteLLM_AppliedBudget" SET spend = 4.5, budget_reset_at = %s WHERE entity_id = %s',
        ("2027-02-02", "limits-b"),
    )
    _ = await database.connection.execute(
        'UPDATE "LiteLLM_UserTable" SET max_budget = 12 WHERE user_id = %s', ("limits-b",)
    )

    _ = await apply_user_limits(database, ("limits-b",))
    _ = await apply_user_limits(database, ("limits-b",))

    assert await database.rows(OWN_BUDGET, "limits-b") == [
        {
            "max_budget": 12.0,
            "tpm_limit": None,
            "budget_duration": "30d",
            "spend": 4.5,
            "resets": "2027-02-02 00:00:00",
            "rule_resets": "9999-12-31 00:00:00",
        }
    ]


async def test_a_new_duration_restarts_the_period_at_the_reset_time_the_edit_wrote(database: Database) -> None:
    await database.enter("on", "done")
    await database.user("limits-c", max_budget=10.0, budget_duration="30d", budget_reset_at="2027-01-01")
    _ = await apply_user_limits(database, ("limits-c",))
    _ = await database.connection.execute(
        'UPDATE "LiteLLM_UserTable" SET budget_duration = %s, budget_reset_at = %s WHERE user_id = %s',
        ("7d", "2026-12-29", "limits-c"),
    )

    _ = await apply_user_limits(database, ("limits-c",))

    rows: Final = await database.rows(OWN_BUDGET, "limits-c")
    assert [(row["budget_duration"], row["resets"]) for row in rows] == [("7d", "2026-12-29 00:00:00")]


async def test_removing_every_limit_returns_the_period_spend_to_the_user_row(database: Database) -> None:
    await database.enter("on", "done")
    await database.user("limits-d", max_budget=10.0, spend=1.25)
    _ = await apply_user_limits(database, ("limits-d",))
    _ = await database.connection.execute(
        'UPDATE "LiteLLM_AppliedBudget" SET spend = 3.5 WHERE entity_id = %s', ("limits-d",)
    )
    _ = await database.connection.execute(
        'UPDATE "LiteLLM_UserTable" SET max_budget = NULL WHERE user_id = %s', ("limits-d",)
    )

    _ = await apply_user_limits(database, ("limits-d",))

    assert (
        await database.rows(OWN_BUDGET, "limits-d"),
        await database.rows('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id = %s', "limits-d"),
        await database.rows(
            'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', "applied-own:user:limits-d"
        ),
    ) == ([], [{"spend": 4.75}], [])


async def test_deleting_a_user_drops_its_applied_budget_and_keeps_a_shared_budget_rule(database: Database) -> None:
    await database.enter("on", "done")
    await database.user("limits-e", max_budget=10.0)
    await database.user("limits-kept", max_budget=10.0)
    _ = await apply_user_limits(database, ("limits-e", "limits-kept"))
    _ = await database.connection.execute(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
        ("limits-shared", "test", "test"),
    )
    _ = await database.connection.execute(
        'INSERT INTO "LiteLLM_AppliedBudget" (id, entity_type, entity_id, budget_id, updated_at) '
        "VALUES (%s, 'user', %s, %s, NOW())",
        ("limits-shared-row", "limits-e", "limits-shared"),
    )

    await delete_applied_budgets(database, "user", ("limits-e",))

    assert (
        await database.rows(
            'SELECT entity_id FROM "LiteLLM_AppliedBudget" WHERE entity_id LIKE %s ORDER BY 1', "limits-%"
        ),
        await database.rows(
            'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id LIKE %s ORDER BY 1', "%limits-%"
        ),
    ) == (
        [{"entity_id": "limits-kept"}],
        [{"budget_id": "applied-own:user:limits-kept"}, {"budget_id": "limits-shared"}],
    )
