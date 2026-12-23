import os
import re
from datetime import datetime
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Final

import psycopg
import pytest
from psycopg.rows import dict_row

from litellm.proxy.applied_budgets.limits import apply_user_limits, delete_applied_budgets
from litellm.proxy.applied_budgets.spend import USER_SPEND_SQL, record_user_total_spend, user_period_spend
from litellm.proxy.applied_budgets.store import follow_state
from litellm.repositories.unit_of_work import UserSpendResetWrites

OWN_BUDGET: Final = """
SELECT b.max_budget, b.tpm_limit, b.budget_duration, a.spend, a.budget_reset_at::text AS resets,
    b.budget_reset_at::text AS rule_resets
FROM "LiteLLM_AppliedBudget" AS a JOIN "LiteLLM_BudgetTable" AS b USING (budget_id)
WHERE a.entity_type = 'user' AND a.entity_id = %s
"""


def _psycopg(query: str) -> str:
    return re.sub(r"\$(\d+)", r"%(p\1)s", query.replace("%", "%%"))


def _named(args: Sequence[object]) -> dict[str, object]:
    return {f"p{position}": value for position, value in enumerate(args, start=1)}


@dataclass(frozen=True, slots=True)
class Database:
    connection: psycopg.AsyncConnection[dict[str, object]]

    async def query_raw(self, query: str, *args: object) -> object:
        cursor: Final = await self.connection.execute(_psycopg(query), _named(args))  # pyright: ignore[reportArgumentType]  # the product SQL is a constant
        return await cursor.fetchall()

    async def execute_raw(self, query: str, *args: object) -> int:
        cursor: Final = await self.connection.execute(_psycopg(query), _named(args))  # pyright: ignore[reportArgumentType]  # the product SQL is a constant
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


@dataclass(frozen=True, slots=True)
class Batch:
    statements: list[tuple[str, tuple[object, ...]]]

    def execute_raw(self, query: str, *args: object) -> None:
        self.statements.append((query, args))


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
        'UPDATE "LiteLLM_AppliedBudget" SET spend = 4.5 WHERE entity_id = %s', ("limits-b",)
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
            "resets": "2027-01-01 00:00:00",
            "rule_resets": "9999-12-31 00:00:00",
        }
    ]


async def test_the_applied_budget_resets_when_the_user_row_says_so(database: Database) -> None:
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


SPEND: Final = """
SELECT u.spend AS legacy, u.total_spend AS lifetime, COALESCE(a.spend, 0) AS applied,
    COALESCE(a.unrecorded_total_spend, 0) AS waiting
FROM "LiteLLM_UserTable" AS u
LEFT JOIN "LiteLLM_AppliedBudget" AS a ON a.entity_type = 'user' AND a.entity_id = u.user_id
WHERE u.user_id = %s
"""


@pytest.mark.parametrize(
    ("mode", "phase", "spend"),
    [
        ("on", "copying_limits", {"legacy": 0.75, "lifetime": 0.75, "applied": 0.0, "waiting": 0.0}),
        ("on", "moving_spend", {"legacy": 0.0, "lifetime": 0.0, "applied": 0.75, "waiting": 0.75}),
        ("on", "done", {"legacy": 0.0, "lifetime": 0.0, "applied": 0.75, "waiting": 0.75}),
        ("rolled_back", "copying_back", {"legacy": 0.75, "lifetime": 0.75, "applied": 0.0, "waiting": 0.0}),
    ],
)
async def test_a_flushed_cost_lands_once_on_the_side_the_stored_state_names(
    database: Database, mode: str, phase: str, spend: dict[str, float]
) -> None:
    await database.enter("on", "done")
    await database.user("spend-a", max_budget=10.0)
    _ = await apply_user_limits(database, ("spend-a",))
    await database.enter(mode, phase)

    _ = await database.execute_raw(USER_SPEND_SQL, ["spend-a"], [0.75])

    assert await database.rows(SPEND, "spend-a") == [spend]


async def test_a_user_with_no_applied_budget_keeps_the_legacy_write_while_on(database: Database) -> None:
    await database.enter("on", "done")
    await database.user("spend-b")

    _ = await database.execute_raw(USER_SPEND_SQL, ["spend-b"], [0.75])

    assert await database.rows(SPEND, "spend-b") == [{"legacy": 0.75, "lifetime": 0.75, "applied": 0.0, "waiting": 0.0}]


async def test_a_user_with_two_applied_budgets_is_charged_on_both_and_its_lifetime_spend_once(
    database: Database,
) -> None:
    await database.enter("on", "done")
    await database.user("spend-c", max_budget=10.0)
    _ = await apply_user_limits(database, ("spend-c",))
    _ = await database.connection.execute(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
        ("spend-shared", "test", "test"),
    )
    _ = await database.connection.execute(
        'INSERT INTO "LiteLLM_AppliedBudget" (id, entity_type, entity_id, budget_id, updated_at) '
        "VALUES (%s, 'user', %s, %s, NOW())",
        ("spend-shared-row", "spend-c", "spend-shared"),
    )

    _ = await database.execute_raw(USER_SPEND_SQL, ["spend-c"], [0.75])
    _ = await database.execute_raw(USER_SPEND_SQL, ["spend-c"], [0.25])
    recorded: Final = await record_user_total_spend(database)

    assert (
        recorded,
        await database.rows(
            'SELECT spend, unrecorded_total_spend AS waiting FROM "LiteLLM_AppliedBudget" WHERE entity_id = %s',
            "spend-c",
        ),
        await database.rows('SELECT spend, total_spend FROM "LiteLLM_UserTable" WHERE user_id = %s', "spend-c"),
    ) == (1, [{"spend": 1.0, "waiting": 0.0}, {"spend": 1.0, "waiting": 0.0}], [{"spend": 0.0, "total_spend": 1.0}])


async def test_removing_the_limit_records_the_lifetime_spend_that_was_still_waiting(database: Database) -> None:
    await database.enter("on", "done")
    await database.user("spend-d", max_budget=10.0)
    _ = await apply_user_limits(database, ("spend-d",))
    _ = await database.execute_raw(USER_SPEND_SQL, ["spend-d"], [0.75])
    _ = await database.connection.execute(
        'UPDATE "LiteLLM_UserTable" SET max_budget = NULL WHERE user_id = %s', ("spend-d",)
    )

    _ = await apply_user_limits(database, ("spend-d",))

    assert await database.rows(SPEND, "spend-d") == [{"legacy": 0.75, "lifetime": 0.75, "applied": 0.0, "waiting": 0.0}]


@pytest.mark.parametrize(("landed_meanwhile", "left"), [(0.0, 0.0), (1.5, 1.5)], ids=["quiet", "cost lands"])
async def test_a_reset_closes_the_period_on_the_applied_budget_and_keeps_a_cost_that_landed_meanwhile(
    database: Database, landed_meanwhile: float, left: float
) -> None:
    await database.enter("on", "done")
    await database.user("reset-a", max_budget=10.0, budget_duration="30d", budget_reset_at="2026-12-01")
    _ = await apply_user_limits(database, ("reset-a",))
    _ = await database.execute_raw(USER_SPEND_SQL, ["reset-a"], [4.0])
    batch: Final = Batch([])
    UserSpendResetWrites(table=None, batch=batch).queue_spend_reset(  # pyright: ignore[reportArgumentType]  # this reset queues raw statements only
        "reset-a",
        datetime(2026, 12, 31),  # noqa: DTZ001  # the job passes naive UTC
        4.0,
        datetime(2026, 12, 1),  # noqa: DTZ001  # the job passes naive UTC
        expected_max_budget=10.0,
        expected_budget_duration="30d",
    )
    _ = await database.execute_raw(USER_SPEND_SQL, ["reset-a"], [landed_meanwhile])

    for query, args in batch.statements:
        _ = await database.execute_raw(query, *args)

    assert (
        await database.rows(OWN_BUDGET, "reset-a"),
        await database.rows(
            'SELECT spend, budget_reset_at::text AS resets FROM "LiteLLM_UserTable" WHERE user_id = %s', "reset-a"
        ),
    ) == (
        [
            {
                "max_budget": 10.0,
                "tpm_limit": None,
                "budget_duration": "30d",
                "spend": left,
                "resets": "2026-12-31 00:00:00",
                "rule_resets": "9999-12-31 00:00:00",
            }
        ],
        [{"spend": 0.0, "resets": "2026-12-31 00:00:00"}],
    )


async def test_a_counter_rebuild_and_the_user_list_read_the_spend_of_both_sides(database: Database) -> None:
    await database.enter("on", "moving_spend")
    await database.user("both-a", max_budget=10.0, spend=3.0)
    await database.user("both-b", spend=5.0)
    _ = await apply_user_limits(database, ("both-a",))
    _ = await database.execute_raw(USER_SPEND_SQL, ["both-a"], [4.0])

    assert await user_period_spend(database, ("both-a", "both-b")) == {"both-a": 7.0, "both-b": 5.0}


async def test_a_worker_that_follows_off_asks_nothing_about_applied_spend(database: Database) -> None:
    await database.user("both-c", spend=3.0)
    _ = await follow_state(database)

    assert await user_period_spend(database, ("both-c",)) == {}
