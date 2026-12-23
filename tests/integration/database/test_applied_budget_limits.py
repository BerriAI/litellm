import json
import os
import re
from collections.abc import AsyncIterator, Awaitable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final, Literal

import psycopg
import pytest
from psycopg.rows import dict_row
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.entities import (
    AGENT,
    APP_CUSTOMER_ORG,
    CUSTOMER_MEMBER,
    CUSTOMER_ORG,
    END_USER,
    KEY,
    MIGRATED,
    MODEL_ACCESS_GROUP,
    MOVE_KEY_BUDGETS_SQL,
    ORGANIZATION,
    ORGANIZATION_MEMBER,
    PROJECT,
    TAG,
    TEAM,
    TEAM_MEMBER,
    EntitySpec,
    compound_entity_id,
)
from litellm.proxy.applied_budgets.job import run_migration, run_step
from litellm.proxy.applied_budgets.limits import (
    OverlappingKey,
    apply_entity_limits,
    apply_user_limits,
    delete_applied_budgets,
    overlapping_keys,
)
from litellm.proxy.applied_budgets.spend import (
    USER_SPEND_SQL,
    add_linked_spend,
    charge_linked,
    entity_period_spend,
    record_total_spends,
    user_period_spend,
)
from litellm.proxy.applied_budgets.state import MigrationState, request_mode
from litellm.proxy.applied_budgets.statements import (
    add_spend,
    apply_limits,
    move_spend,
    record_total_spend,
    return_due_spend,
    return_spend,
)
from litellm.proxy.applied_budgets.store import follow_state, load_state, reported_state, save_state
from litellm.proxy.applied_budgets.windows import ADD_WINDOW_SPEND_SQL, APPLIED_WINDOW_SPEND_SQL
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

    @asynccontextmanager
    async def tx(self) -> AsyncIterator["Database"]:
        async with self.connection.transaction():
            yield self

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
            f'INSERT INTO "LiteLLM_UserTable" (user_id{names}) VALUES (%s{", %s" * len(columns)})',  # pyright: ignore[reportArgumentType]  # column names are test literals
            (user_id, *columns.values()),
        )


@dataclass(frozen=True, slots=True)
class CrashesAfterTheMove(Database):
    async def execute_raw(self, query: str, *args: object) -> int:
        changed: Final = await Database.execute_raw(self, query, *args)
        if "LiteLLM_AppliedBudgetMigration" in query:
            raise RuntimeError("lost connection")
        return changed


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
    recorded: Final = await record_total_spends(database)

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


USER_MONEY: Final = """
SELECT u.user_id, u.spend AS legacy, a.spend AS applied, u.total_spend + COALESCE(a.unrecorded_total_spend, 0) AS total
FROM "LiteLLM_UserTable" AS u
LEFT JOIN "LiteLLM_AppliedBudget" AS a ON a.entity_type = 'user' AND a.entity_id = u.user_id
WHERE u.user_id LIKE %s ORDER BY u.user_id
"""


async def _switch(database: Database, mode: Literal["on", "rolled_back"]) -> None:
    stored: Final = await load_state(database)
    requested: Final = request_mode(stored, mode)
    assert isinstance(requested, MigrationState), requested
    assert await save_state(database, expected=stored, new=requested)


async def _worker_reports(database: Database, worker_id: str, report: str | None) -> None:
    _ = await database.connection.execute(
        'INSERT INTO "LiteLLM_ProxyWorkerHeartbeat" (worker_id, hostname, last_heartbeat_at, applied_budgets_state) '
        "VALUES (%s, 'test', NOW(), %s) ON CONFLICT (worker_id) DO UPDATE SET "
        "applied_budgets_state = EXCLUDED.applied_budgets_state, last_heartbeat_at = NOW()",
        (worker_id, report),
    )


async def _run_phase(database: Database) -> None:
    await _worker_reports(database, "job-worker", reported_state(await load_state(database)))
    results: Final = [await run_migration(database) for _ in MIGRATED]
    assert next(result for result in results if result != "moved") == "phase_done"


async def test_the_full_cycle_keeps_every_cost_exactly_once(database: Database) -> None:
    _ = await database.connection.execute('DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"')
    await database.user("cycle-a", max_budget=10.0, spend=3.0, total_spend=30.0)
    await database.user("cycle-b", spend=5.0, total_spend=50.0)

    await _switch(database, "on")
    await _run_phase(database)
    _ = await database.execute_raw(USER_SPEND_SQL, ["cycle-a", "cycle-b"], [1.0, 1.0])
    copied: Final = await database.rows(USER_MONEY, "cycle-%")
    await _run_phase(database)
    _ = await database.execute_raw(USER_SPEND_SQL, ["cycle-a", "cycle-b"], [1.0, 1.0])
    moved: Final = await database.rows(USER_MONEY, "cycle-%")
    await _switch(database, "rolled_back")
    _ = await database.execute_raw(USER_SPEND_SQL, ["cycle-a", "cycle-b"], [1.0, 1.0])
    await _run_phase(database)
    returned: Final = await database.rows(USER_MONEY, "cycle-%")
    await _switch(database, "on")
    await _run_phase(database)
    await _run_phase(database)
    _ = await database.execute_raw(USER_SPEND_SQL, ["cycle-a", "cycle-b"], [1.0, 1.0])

    assert (copied, moved, returned, await database.rows(USER_MONEY, "cycle-%"), await load_state(database)) == (
        [
            {"user_id": "cycle-a", "legacy": 3.0, "applied": 1.0, "total": 31.0},
            {"user_id": "cycle-b", "legacy": 6.0, "applied": None, "total": 51.0},
        ],
        [
            {"user_id": "cycle-a", "legacy": 0.0, "applied": 5.0, "total": 32.0},
            {"user_id": "cycle-b", "legacy": 7.0, "applied": None, "total": 52.0},
        ],
        [
            {"user_id": "cycle-a", "legacy": 6.0, "applied": 0.0, "total": 33.0},
            {"user_id": "cycle-b", "legacy": 8.0, "applied": None, "total": 53.0},
        ],
        [
            {"user_id": "cycle-a", "legacy": 0.0, "applied": 7.0, "total": 34.0},
            {"user_id": "cycle-b", "legacy": 9.0, "applied": None, "total": 54.0},
        ],
        MigrationState(mode="on", phase="done", cursor=None, run=3),
    )


@pytest.mark.parametrize("report", [None, "1:off:done"], ids=["older release", "has not seen the switch"])
async def test_the_job_waits_for_a_live_worker_that_does_not_report_the_stored_state(
    database: Database, report: str | None
) -> None:
    _ = await database.connection.execute('DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"')
    await database.user("wait-a", max_budget=10.0, spend=3.0)
    await _switch(database, "on")
    await _worker_reports(database, "caught-up", reported_state(await load_state(database)))
    await _worker_reports(database, "behind", report)

    assert (await run_step(database), await database.rows(USER_MONEY, "wait-%")) == (
        "waiting_for_workers",
        [{"user_id": "wait-a", "legacy": 3.0, "applied": None, "total": 0.0}],
    )


async def test_a_batch_that_fails_midway_leaves_the_spend_and_the_cursor_where_they_were(database: Database) -> None:
    _ = await database.connection.execute('DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"')
    await database.user("crash-a", max_budget=10.0, spend=3.0)
    await _switch(database, "on")
    await _run_phase(database)
    before: Final = await load_state(database)
    await _worker_reports(database, "job-worker", reported_state(before))

    with pytest.raises(RuntimeError, match="lost connection"):
        _ = await run_step(CrashesAfterTheMove(database.connection))

    assert (await database.rows(USER_MONEY, "crash-%"), await load_state(database)) == (
        [{"user_id": "crash-a", "legacy": 3.0, "applied": 0.0, "total": 0.0}],
        before,
    )


LINKED_ROWS: Final = """
SELECT a.id, a.budget_id, a.spend AS applied, a.unrecorded_total_spend AS unrecorded
FROM "LiteLLM_AppliedBudget" AS a WHERE a.entity_type = %s AND a.entity_id = %s ORDER BY a.id
"""


@pytest.mark.parametrize(
    ("spec", "insert", "keys", "entity_id", "legacy"),
    [
        pytest.param(
            TAG,
            """INSERT INTO "LiteLLM_TagTable" (tag_name, budget_id, spend, total_spend, updated_at)
               VALUES ('linked-tag', 'linked-rule', 4, 9, NOW())""",
            (["linked-tag"],),
            "linked-tag",
            """SELECT spend, total_spend FROM "LiteLLM_TagTable" WHERE tag_name = 'linked-tag'""",
            id="tag",
        ),
        pytest.param(
            TEAM_MEMBER,
            """INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id, budget_id, spend, total_spend)
               VALUES ('linked:user', 'linked-team', 'linked-rule', 4, 9)""",
            (["linked-team"], ["linked:user"]),
            compound_entity_id("linked:user", "linked-team"),
            """SELECT spend, total_spend FROM "LiteLLM_TeamMembership"
               WHERE user_id = 'linked:user' AND team_id = 'linked-team'""",
            id="team_member",
        ),
    ],
)
async def test_an_entity_linked_to_a_shared_budget_moves_its_spend_there_and_back_exactly_once(
    database: Database,
    spec: EntitySpec,
    insert: LiteralString,
    keys: tuple[list[str], ...],
    entity_id: str,
    legacy: LiteralString,
) -> None:
    await database.enter("on", "moving_spend")
    _ = await database.rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
           VALUES ('linked-rule', 50, 'test', 'test', NOW()) RETURNING budget_id"""
    )
    _ = await database.connection.execute(insert)
    link: Final = f"legacy-link:{spec.entity_type}:{entity_id}"

    _ = await database.execute_raw(apply_limits(spec), *keys)
    _ = await database.execute_raw(apply_limits(spec), *keys)
    _ = await database.execute_raw(move_spend(spec), *keys)
    _ = await database.execute_raw(add_spend(spec), *keys, [1.5])
    moved: Final = (await database.rows(LINKED_ROWS, spec.entity_type, entity_id), await database.rows(legacy))
    await database.enter("rolled_back", "copying_back")
    _ = await database.execute_raw(return_spend(spec), *keys)
    _ = await database.execute_raw(add_spend(spec), *keys, [0.25])

    assert (
        moved,
        await database.rows(LINKED_ROWS, spec.entity_type, entity_id),
        await database.rows(legacy),
    ) == (
        (
            [{"id": link, "budget_id": "linked-rule", "applied": 5.5, "unrecorded": 1.5}],
            [{"spend": 0.0, "total_spend": 9.0}],
        ),
        [{"id": link, "budget_id": "linked-rule", "applied": 0.0, "unrecorded": 0.0}],
        [{"spend": 5.75, "total_spend": 10.75}],
    )


@pytest.mark.parametrize(
    ("spec", "insert", "keys", "legacy"),
    [
        pytest.param(
            TAG,
            """INSERT INTO "LiteLLM_TagTable" (tag_name, budget_id, spend, total_spend, updated_at)
               VALUES ('due-tag', %s, 4, 9, NOW())""",
            (["due-tag"],),
            """SELECT budget_id, spend, total_spend FROM "LiteLLM_TagTable"
               WHERE tag_name = 'due-tag' ORDER BY budget_id""",
            id="tag",
        ),
        pytest.param(
            TEAM_MEMBER,
            """INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id, budget_id, spend, total_spend)
               VALUES ('12:due', %s || '-team', %s, 4, 9)""",
            (["due-rule-team", "later-rule-team"], ["12:due", "12:due"]),
            """SELECT budget_id, spend, total_spend FROM "LiteLLM_TeamMembership"
               WHERE user_id = '12:due' ORDER BY budget_id""",
            id="team_member",
        ),
    ],
)
async def test_only_spend_on_a_due_shared_budget_returns_to_its_row_and_lifetime_spend_follows_once(
    database: Database, spec: EntitySpec, insert: LiteralString, keys: tuple[list[str], ...], legacy: LiteralString
) -> None:
    await database.enter("on", "done")
    now: Final = datetime(2030, 1, 1)
    _ = await database.rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, budget_reset_at, created_by, updated_by, updated_at)
           VALUES ('due-rule', 50, %s, 'test', 'test', NOW()), ('later-rule', 50, %s, 'test', 'test', NOW())
           RETURNING budget_id""",
        now - timedelta(seconds=1),
        now + timedelta(seconds=1),
    )
    rules: Final = ("due-rule", "later-rule") if spec is TEAM_MEMBER else ("due-rule",)
    for rule in rules:
        _ = await database.connection.execute(insert, (rule,) * insert.count("%s"))
    costs: Final = [1.5] * len(keys[0])
    _ = await database.execute_raw(apply_limits(spec), *keys)
    _ = await database.execute_raw(move_spend(spec), *keys)
    _ = await database.execute_raw(add_spend(spec), *keys, costs)

    _ = await database.execute_raw(return_due_spend(spec), now)
    _ = await database.execute_raw(return_due_spend(spec), now)
    _ = await database.execute_raw(record_total_spend(spec), 10)
    _ = await database.execute_raw(record_total_spend(spec), 10)

    assert (
        await database.rows(legacy)
        == [
            {"budget_id": "due-rule", "spend": 5.5, "total_spend": 10.5},
            {"budget_id": "later-rule", "spend": 0.0, "total_spend": 10.5},
        ][: len(rules)]
    )


async def test_period_spend_of_an_organization_and_its_member_adds_both_sides(database: Database) -> None:
    await database.enter("on", "moving_spend")
    _ = await database.connection.execute(
        """WITH rule AS (
               INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
               VALUES ('read-rule', 50, 'test', 'test', NOW())
           ), member AS (INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('read:user')),
           organization AS (
               INSERT INTO "LiteLLM_OrganizationTable"
                   (organization_id, organization_alias, budget_id, spend, created_by, updated_by, updated_at)
               VALUES ('read-org', 'read-org', 'read-rule', 4, 'test', 'test', NOW()),
                      ('read-idle', 'read-idle', 'read-rule', 2, 'test', 'test', NOW())
           )
           INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, budget_id, spend, updated_at)
           VALUES ('read:user', 'read-org', 'read-rule', 3, NOW())"""
    )
    _ = await database.execute_raw(apply_limits(ORGANIZATION), ["read-org"])
    _ = await database.execute_raw(add_spend(ORGANIZATION), ["read-org"], [1.5])
    _ = await database.execute_raw(apply_limits(ORGANIZATION_MEMBER), ["read-org"], ["read:user"])
    _ = await database.execute_raw(add_spend(ORGANIZATION_MEMBER), ["read-org"], ["read:user"], [0.25])
    await follow_state(database)

    assert (
        await entity_period_spend(database, ORGANIZATION, [("read-org",), ("read-idle",), ("read-missing",)]),
        await entity_period_spend(database, ORGANIZATION_MEMBER, [("read-org", "read:user")]),
    ) == ({"read-org": 5.5, "read-idle": 2.0}, {compound_entity_id("read:user", "read-org"): 3.25})


@dataclass(frozen=True, slots=True)
class Flush:
    database: Database
    waiting: list[Awaitable[int]]

    def execute_raw(self, query: LiteralString, *args: object) -> None:
        self.waiting.append(self.database.execute_raw(query, *args))


@pytest.mark.parametrize(
    ("spec", "insert", "keys", "entity_id", "legacy"),
    [
        pytest.param(
            ORGANIZATION,
            """INSERT INTO "LiteLLM_OrganizationTable"
                   (organization_id, organization_alias, budget_id, created_by, updated_by, updated_at)
               VALUES ('flush-org', 'flush-org', 'flush-rule', 'test', 'test', NOW())""",
            ("flush-org",),
            "flush-org",
            """SELECT spend, total_spend FROM "LiteLLM_OrganizationTable" WHERE organization_id = 'flush-org'""",
            id="organization",
        ),
        pytest.param(
            ORGANIZATION_MEMBER,
            """WITH member AS (INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('flush-user')),
               organization AS (
                   INSERT INTO "LiteLLM_OrganizationTable"
                       (organization_id, organization_alias, budget_id, created_by, updated_by, updated_at)
                   VALUES ('flush-org', 'flush-org', 'flush-rule', 'test', 'test', NOW())
               )
               INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, budget_id, updated_at)
               VALUES ('flush-user', 'flush-org', 'flush-rule', NOW())""",
            ("flush-org", "flush-user"),
            compound_entity_id("flush-user", "flush-org"),
            """SELECT spend, total_spend FROM "LiteLLM_OrganizationMembership"
               WHERE user_id = 'flush-user' AND organization_id = 'flush-org'""",
            id="organization_member",
        ),
        pytest.param(
            PROJECT,
            """INSERT INTO "LiteLLM_ProjectTable" (project_id, budget_id, created_by, updated_by, updated_at)
               VALUES ('flush-project', 'flush-rule', 'test', 'test', NOW())""",
            ("flush-project",),
            "flush-project",
            """SELECT spend, total_spend FROM "LiteLLM_ProjectTable" WHERE project_id = 'flush-project'""",
            id="project",
        ),
        pytest.param(
            TAG,
            """INSERT INTO "LiteLLM_TagTable" (tag_name, budget_id, updated_at)
               VALUES ('flush-tag', 'flush-rule', NOW())""",
            ("flush-tag",),
            "flush-tag",
            """SELECT spend, total_spend FROM "LiteLLM_TagTable" WHERE tag_name = 'flush-tag'""",
            id="tag",
        ),
        pytest.param(
            MODEL_ACCESS_GROUP,
            """INSERT INTO "LiteLLM_ModelAccessGroupBudgetTable" (access_group_name, budget_id, updated_at)
               VALUES ('flush-group', 'flush-rule', NOW())""",
            ("flush-group",),
            "flush-group",
            """SELECT spend, total_spend FROM "LiteLLM_ModelAccessGroupBudgetTable"
               WHERE access_group_name = 'flush-group'""",
            id="model_access_group",
        ),
        pytest.param(
            END_USER,
            """INSERT INTO "LiteLLM_EndUserTable" (user_id, budget_id) VALUES ('flush-end-user', 'flush-rule')""",
            ("flush-end-user",),
            "flush-end-user",
            """SELECT spend, total_spend FROM "LiteLLM_EndUserTable" WHERE user_id = 'flush-end-user'""",
            id="end_user",
        ),
    ],
)
async def test_a_flush_charges_a_linked_entity_the_job_never_saw_on_its_shared_budget(
    database: Database,
    spec: EntitySpec,
    insert: LiteralString,
    keys: tuple[str, ...],
    entity_id: str,
    legacy: LiteralString,
) -> None:
    await database.enter("on", "done")
    _ = await database.rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
           VALUES ('flush-rule', 50, 'test', 'test', NOW()) RETURNING budget_id"""
    )
    _ = await database.connection.execute(insert)
    flush: Final = Flush(database, [])

    add_linked_spend(flush, spec, [(keys, 0.5)])
    add_linked_spend(flush, spec, [(keys, 0.25)])
    for statement in flush.waiting:
        _ = await statement

    assert (await database.rows(LINKED_ROWS, spec.entity_type, entity_id), await database.rows(legacy)) == (
        [
            {
                "id": f"legacy-link:{spec.entity_type}:{entity_id}",
                "budget_id": "flush-rule",
                "applied": 0.75,
                "unrecorded": 0.75,
            }
        ],
        [{"spend": 0.0, "total_spend": 0.0}],
    )


async def test_a_flush_after_the_link_is_removed_returns_the_spend_to_the_row_and_charges_it_there(
    database: Database,
) -> None:
    await database.enter("on", "done")
    _ = await database.rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
           VALUES ('unlink-rule', 50, 'test', 'test', NOW()) RETURNING budget_id"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_TagTable" (tag_name, budget_id, updated_at) VALUES ('unlink-tag', 'unlink-rule', NOW())"""
    )
    flush: Final = Flush(database, [])
    add_linked_spend(flush, TAG, [(("unlink-tag",), 0.75)])
    for statement in flush.waiting:
        _ = await statement
    _ = await database.connection.execute(
        """UPDATE "LiteLLM_TagTable" SET budget_id = NULL WHERE tag_name = 'unlink-tag'"""
    )
    unlinked: Final = Flush(database, [])
    add_linked_spend(unlinked, TAG, [(("unlink-tag",), 1.0)])
    for statement in unlinked.waiting:
        _ = await statement

    assert (
        await database.rows(LINKED_ROWS, "tag", "unlink-tag"),
        await database.rows("""SELECT spend, total_spend FROM "LiteLLM_TagTable" WHERE tag_name = 'unlink-tag'"""),
    ) == ([], [{"spend": 1.75, "total_spend": 1.75}])


@pytest.mark.parametrize(
    ("mode", "phase", "applied", "legacy"),
    [
        ("on", "copying_limits", 0.0, {"spend": 4.5, "total_spend": 4.5}),
        ("on", "done", 0.5, {"spend": 4.0, "total_spend": 3.0}),
    ],
    ids=["legacy side", "applied side"],
)
async def test_a_team_member_cost_starts_its_lifetime_spend_at_the_period_spend_only_on_the_legacy_side(
    database: Database, mode: Literal["on"], phase: Literal["copying_limits", "done"], applied: float, legacy: object
) -> None:
    await database.enter(mode, phase)
    _ = await database.connection.execute(
        """WITH rule AS (
               INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
               VALUES ('member-rule', 50, 'test', 'test', NOW())
           )
           INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id, budget_id, spend, total_spend)
           VALUES ('member:user', 'member-team', 'member-rule', 4, 3)"""
    )

    await charge_linked(database, TEAM_MEMBER, [(("member-team", "member:user"), 0.5)])

    assert (
        await database.rows(
            """SELECT spend AS applied FROM "LiteLLM_AppliedBudget" WHERE entity_type = 'team_member'"""
        ),
        await database.rows(
            """SELECT spend, total_spend FROM "LiteLLM_TeamMembership"
               WHERE user_id = 'member:user' AND team_id = 'member-team'"""
        ),
    ) == ([{"applied": applied}], [legacy])


async def test_a_team_cost_follows_its_limits_between_the_team_row_and_its_applied_budget(database: Database) -> None:
    await database.enter("on", "done")
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_TeamTable" (team_id, max_budget, spend, total_spend, updated_at)
           VALUES ('own-team', 10, 2, 7, NOW())"""
    )
    flush: Final = Flush(database, [])
    team: Final[LiteralString] = """SELECT spend, total_spend FROM "LiteLLM_TeamTable" WHERE team_id = 'own-team'"""
    applied: Final[LiteralString] = """
        SELECT a.spend, a.unrecorded_total_spend AS unrecorded, b.max_budget
        FROM "LiteLLM_AppliedBudget" AS a JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = a.budget_id
        WHERE a.entity_type = 'team' AND a.entity_id = 'own-team'"""

    add_linked_spend(flush, TEAM, [(("own-team",), 0.5)])
    for statement in flush.waiting:
        _ = await statement
    limited: Final = (await database.rows(applied), await database.rows(team))
    _ = await database.connection.execute("""UPDATE "LiteLLM_TeamTable" SET max_budget = NULL""")
    flush.waiting.clear()
    add_linked_spend(flush, TEAM, [(("own-team",), 0.25)])
    for statement in flush.waiting:
        _ = await statement

    assert (limited, await database.rows(applied), await database.rows(team)) == (
        ([{"spend": 0.5, "unrecorded": 0.5, "max_budget": 10.0}], [{"spend": 2.0, "total_spend": 7.0}]),
        [],
        [{"spend": 2.75, "total_spend": 7.75}],
    )


KEY_BUDGETS: Final[LiteralString] = """
SELECT a.entity_id AS key, (a.budget_id LIKE 'applied-own:key:%%') AS own, b.max_budget, b.tpm_limit, b.soft_budget,
    a.spend
FROM "LiteLLM_AppliedBudget" AS a JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = a.budget_id
WHERE a.entity_type = 'key' ORDER BY a.entity_id
"""
KEY_ROWS: Final[LiteralString] = """
SELECT token, spend, total_spend FROM "LiteLLM_VerificationToken" ORDER BY token
"""


async def _charge_keys(database: Database, cost: float) -> None:
    flush: Final = Flush(database, [])
    add_linked_spend(flush, KEY, [((token,), cost) for token in ("linked", "overlap", "own", "unlimited")])
    for statement in flush.waiting:
        _ = await statement


async def test_a_key_with_its_own_limit_gets_the_values_in_effect_and_no_applied_budget_for_its_shared_rule(
    database: Database,
) -> None:
    await database.enter("on", "done")
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, tpm_limit, soft_budget, created_by, updated_by,
               updated_at)
           VALUES ('shared', 50, 900, 40, 't', 't', NOW())"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_VerificationToken" (token, max_budget, budget_id, spend, total_spend)
           VALUES ('own', 5, NULL, 1, 1), ('linked', NULL, 'shared', 1, 1), ('overlap', 7, 'shared', 1, 1),
               ('unlimited', NULL, NULL, 1, 1)"""
    )

    await _charge_keys(database, 0.25)
    charged: Final = (await database.rows(KEY_BUDGETS), await database.rows(KEY_ROWS))
    _ = await database.connection.execute(
        """UPDATE "LiteLLM_VerificationToken" SET max_budget = NULL WHERE token = 'overlap'"""
    )
    await _charge_keys(database, 0.5)

    assert (charged, await database.rows(KEY_BUDGETS), await database.rows(KEY_ROWS)) == (
        (
            [
                {
                    "key": "linked",
                    "own": False,
                    "max_budget": 50.0,
                    "tpm_limit": 900,
                    "soft_budget": 40.0,
                    "spend": 0.25,
                },
                {
                    "key": "overlap",
                    "own": True,
                    "max_budget": 7.0,
                    "tpm_limit": 900,
                    "soft_budget": 40.0,
                    "spend": 0.25,
                },
                {"key": "own", "own": True, "max_budget": 5.0, "tpm_limit": None, "soft_budget": None, "spend": 0.25},
            ],
            [
                {"token": "linked", "spend": 1.0, "total_spend": 1.0},
                {"token": "overlap", "spend": 1.0, "total_spend": 1.0},
                {"token": "own", "spend": 1.0, "total_spend": 1.0},
                {"token": "unlimited", "spend": 1.25, "total_spend": 1.25},
            ],
        ),
        [
            {"key": "linked", "own": False, "max_budget": 50.0, "tpm_limit": 900, "soft_budget": 40.0, "spend": 0.75},
            {"key": "overlap", "own": False, "max_budget": 50.0, "tpm_limit": 900, "soft_budget": 40.0, "spend": 0.5},
            {"key": "own", "own": True, "max_budget": 5.0, "tpm_limit": None, "soft_budget": None, "spend": 0.75},
        ],
        [
            {"token": "linked", "spend": 1.0, "total_spend": 1.0},
            {"token": "overlap", "spend": 1.25, "total_spend": 1.25},
            {"token": "own", "spend": 1.0, "total_spend": 1.0},
            {"token": "unlimited", "spend": 1.75, "total_spend": 1.75},
        ],
    )


async def test_applied_budgets_of_a_deleted_key_are_dropped_and_its_shared_rule_is_kept(database: Database) -> None:
    await database.enter("on", "done")
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
           VALUES ('shared', 50, 't', 't', NOW())"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_VerificationToken" (token, max_budget, budget_id)
           VALUES ('own', 5, NULL), ('linked', NULL, 'shared'), ('overlap', 7, 'shared'), ('unlimited', NULL, NULL)"""
    )
    await _charge_keys(database, 0.25)
    _ = await database.connection.execute("""DELETE FROM "LiteLLM_VerificationToken" WHERE token <> 'overlap'""")

    _ = await record_total_spends(database)

    assert (
        await database.rows("""SELECT entity_id FROM "LiteLLM_AppliedBudget" WHERE entity_type = 'key'"""),
        await database.rows("""SELECT budget_id FROM "LiteLLM_BudgetTable" ORDER BY budget_id"""),
    ) == ([{"entity_id": "overlap"}], [{"budget_id": "applied-own:key:overlap"}, {"budget_id": "shared"}])


async def test_a_regenerated_key_keeps_charging_the_applied_budgets_it_had(database: Database) -> None:
    await database.enter("on", "done")
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
           VALUES ('shared', 50, 't', 't', NOW())"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_VerificationToken" (token, max_budget, budget_id)
           VALUES ('own', 5, NULL), ('linked', NULL, 'shared'), ('overlap', 7, 'shared'), ('unlimited', NULL, NULL)"""
    )
    await _charge_keys(database, 0.25)

    for token in ("linked", "own"):
        _ = await database.execute_raw(
            """UPDATE "LiteLLM_VerificationToken" SET token = $2 WHERE token = $1""", token, f"new-{token}"
        )
        _ = await database.execute_raw(MOVE_KEY_BUDGETS_SQL, token, f"new-{token}")
    flush: Final = Flush(database, [])
    add_linked_spend(flush, KEY, [((token,), 0.5) for token in ("new-linked", "new-own")])
    for statement in flush.waiting:
        _ = await statement

    assert await database.rows(
        """SELECT entity_id, budget_id, spend FROM "LiteLLM_AppliedBudget" WHERE entity_type = 'key'
           ORDER BY entity_id"""
    ) == [
        {"entity_id": "new-linked", "budget_id": "shared", "spend": 0.75},
        {"entity_id": "new-own", "budget_id": "applied-own:key:new-own", "spend": 0.75},
        {"entity_id": "overlap", "budget_id": "applied-own:key:overlap", "spend": 0.25},
    ]


async def test_only_keys_with_a_limit_of_their_own_and_a_shared_rule_are_listed_as_overlapping(
    database: Database,
) -> None:
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
           VALUES ('shared', 50, 't', 't', NOW())"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, max_budget, rpm_limit, budget_id)
           VALUES ('own', NULL, 5, NULL, NULL), ('linked', NULL, NULL, NULL, 'shared'),
               ('overlap-a', 'first', 7, NULL, 'shared'), ('overlap-b', NULL, NULL, 10, 'shared'),
               ('overlap-c', NULL, 1, NULL, 'shared')"""
    )

    first_page: Final = await overlapping_keys(database, "", 2)

    assert (first_page, await overlapping_keys(database, first_page[-1].token, 2)) == (
        (
            OverlappingKey(token="overlap-a", key_alias="first", budget_id="shared"),
            OverlappingKey(token="overlap-b", key_alias=None, budget_id="shared"),
        ),
        (OverlappingKey(token="overlap-c", key_alias=None, budget_id="shared"),),
    )


AGENT_BUDGETS: Final[LiteralString] = """
SELECT a.entity_id AS agent, b.tpm_limit, b.rpm_limit, a.spend
FROM "LiteLLM_AppliedBudget" AS a JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = a.budget_id
WHERE a.entity_type = 'agent' ORDER BY a.entity_id
"""


async def test_an_agent_with_a_rate_limit_gets_an_applied_budget_and_keeps_its_spend_on_its_own_row(
    database: Database,
) -> None:
    await database.enter("on", "moving_spend")
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, tpm_limit, rpm_limit, spend,
               created_by, updated_by)
           VALUES ('limited', 'limited', '{}', 100, NULL, 3, 't', 't'), ('free', 'free', '{}', NULL, NULL, 4, 't', 't')"""
    )

    await _run_phase(database)
    copied: Final = await database.rows(AGENT_BUDGETS)
    _ = await database.connection.execute(
        """UPDATE "LiteLLM_AgentsTable" SET tpm_limit = NULL, rpm_limit = 7 WHERE agent_id = 'limited'"""
    )
    _ = await database.connection.execute("""UPDATE "LiteLLM_AgentsTable" SET rpm_limit = 9 WHERE agent_id = 'free'""")
    await apply_entity_limits(database, AGENT, [("limited",), ("free",)])

    assert (
        copied,
        await database.rows(AGENT_BUDGETS),
        await database.rows("""SELECT agent_id, spend FROM "LiteLLM_AgentsTable" ORDER BY agent_id"""),
    ) == (
        [{"agent": "limited", "tpm_limit": 100, "rpm_limit": None, "spend": 0.0}],
        [
            {"agent": "free", "tpm_limit": None, "rpm_limit": 9, "spend": 0.0},
            {"agent": "limited", "tpm_limit": None, "rpm_limit": 7, "spend": 0.0},
        ],
        [{"agent_id": "free", "spend": 4.0}, {"agent_id": "limited", "spend": 3.0}],
    )


WINDOW_MONEY: Final[LiteralString] = """
SELECT 'legacy' AS side, w.window_duration AS duration, w.spend FROM "LiteLLM_BudgetWindowSpend" AS w
WHERE w.entity_type = 'user' AND w.entity_id = 'windowed'
UNION ALL
SELECT 'applied', b.budget_duration, a.spend FROM "LiteLLM_AppliedBudget" AS a
JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = a.budget_id
WHERE a.entity_type = 'user' AND a.entity_id = 'windowed' AND a.budget_id LIKE 'applied-window:%%'
ORDER BY 1, 2
"""


async def _charge_window(database: Database, start: datetime, cost: float) -> None:
    _ = await database.execute_raw(
        ADD_WINDOW_SPEND_SQL,
        "user",
        "windowed",
        "1d",
        start.isoformat(),
        cost,
        cost,
        datetime.now(timezone.utc).isoformat(),
        (start + timedelta(days=1)).isoformat(),
    )


async def test_a_budget_window_keeps_every_cost_once_through_the_full_cycle(database: Database) -> None:
    _ = await database.connection.execute('DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"')
    start: Final = datetime(2030, 1, 1, tzinfo=timezone.utc)
    earlier: Final = start - timedelta(days=1)
    await database.user("windowed", spend=0.0)
    _ = await database.execute_raw(
        """UPDATE "LiteLLM_UserTable" SET budget_limits = $1::jsonb WHERE user_id = 'windowed'""",
        json.dumps(
            [
                {
                    "budget_duration": "1d",
                    "max_budget": 5,
                    "window_start": start.isoformat(),
                    "reset_at": (start + timedelta(days=1)).isoformat(),
                },
                {
                    "budget_duration": "7d",
                    "max_budget": "not a number",
                    "window_start": start.isoformat(),
                    "reset_at": (start + timedelta(days=7)).isoformat(),
                },
            ]
        ),
    )
    _ = await database.execute_raw(
        """INSERT INTO "LiteLLM_BudgetWindowSpend" (entity_type, entity_id, window_duration, window_start, spend,
               updated_at)
           VALUES ('user', 'windowed', '1d', $1::text::timestamptz AT TIME ZONE 'UTC', 2, NOW()),
               ('user', 'windowed', '7d', $2::text::timestamptz AT TIME ZONE 'UTC', 9, NOW())""",
        start.isoformat(),
        earlier.isoformat(),
    )

    await _switch(database, "on")
    await _run_phase(database)
    await _charge_window(database, start, 0.5)
    copied: Final = await database.rows(WINDOW_MONEY)
    await _run_phase(database)
    await _charge_window(database, start, 0.5)
    moved: Final = await database.rows(WINDOW_MONEY)
    rules: Final = await database.rows(
        """SELECT budget_id, max_budget FROM "LiteLLM_BudgetTable" WHERE budget_id LIKE 'applied-window:%%'
           ORDER BY budget_id"""
    )
    read: Final = await database.query_raw(APPLIED_WINDOW_SPEND_SQL, "user", "windowed", "1d", start.isoformat())
    await _switch(database, "rolled_back")
    await _charge_window(database, start, 0.5)
    await _run_phase(database)
    returned: Final = await database.rows(WINDOW_MONEY)
    await _switch(database, "on")
    await _run_phase(database)
    await _run_phase(database)
    await _charge_window(database, start + timedelta(days=1), 0.25)

    assert (copied, moved, rules, read, returned, await database.rows(WINDOW_MONEY)) == (
        [
            {"side": "applied", "duration": "1d", "spend": 0.5},
            {"side": "legacy", "duration": "1d", "spend": 2.0},
            {"side": "legacy", "duration": "7d", "spend": 9.0},
        ],
        [{"side": "applied", "duration": "1d", "spend": 3.0}, {"side": "applied", "duration": "7d", "spend": 0.0}],
        [
            {"budget_id": "applied-window:user:windowed:1d", "max_budget": 5.0},
            {"budget_id": "applied-window:user:windowed:7d", "max_budget": None},
        ],
        [{"spend": 3.0}],
        [{"side": "legacy", "duration": "1d", "spend": 3.5}, {"side": "legacy", "duration": "7d", "spend": 0.0}],
        [{"side": "applied", "duration": "1d", "spend": 0.25}, {"side": "applied", "duration": "7d", "spend": 0.0}],
    )


CUSTOMER_MONEY: Final[LiteralString] = """
SELECT 'member' AS row, m.spend AS legacy, a.spend AS applied, a.budget_id
FROM "LiteLLM_CustomerMemberTable" AS m
LEFT JOIN "LiteLLM_AppliedBudget" AS a ON a.entity_type = 'customer_member' AND a.entity_id = m.customer_member_id
UNION ALL
SELECT 'app org', o.spend, a.spend, a.budget_id
FROM "LiteLLM_AppCustomerOrgTable" AS o
LEFT JOIN "LiteLLM_AppliedBudget" AS a
    ON a.entity_type = 'app_customer_org' AND a.entity_id = '5:app-1:org-1'
UNION ALL
SELECT 'org', o.spend, a.spend, a.budget_id
FROM "LiteLLM_CustomerOrganizationTable" AS o
LEFT JOIN "LiteLLM_AppliedBudget" AS a ON a.entity_type = 'customer_org' AND a.entity_id = o.customer_org_id
ORDER BY 1
"""


async def _charge_customers(database: Database, cost: float) -> None:
    flush: Final = Flush(database, [])
    add_linked_spend(flush, CUSTOMER_MEMBER, [(("member-1",), cost)])
    add_linked_spend(flush, APP_CUSTOMER_ORG, [(("app-1", "org-1"), cost)])
    add_linked_spend(flush, CUSTOMER_ORG, [(("org-1",), cost)])
    for statement in flush.waiting:
        _ = await statement


async def test_customer_and_app_rows_charge_one_applied_budget_that_follows_an_override_while_it_lasts(
    database: Database,
) -> None:
    _ = await database.connection.execute('DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"')
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
           VALUES ('base', 10, 't', 't', NOW()), ('raised', 50, 't', 't', NOW())"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_CustomerOrganizationTable" (customer_org_id, spend, created_by, updated_by)
           VALUES ('org-1', 2, 't', 't')"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_CustomerMemberTable"
               (customer_member_id, parent_org_id, spend, budget_id, budget_override_id, budget_override_expires_at,
                created_by, updated_by)
           VALUES ('member-1', 'org-1', 3, 'base', 'raised', NOW() + INTERVAL '1 day', 't', 't')"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_AppTable" (app_id, alias, created_by, updated_by) VALUES ('app-1', 'a', 't', 't')"""
    )
    _ = await database.connection.execute(
        """INSERT INTO "LiteLLM_AppCustomerOrgTable" (app_id, customer_org_id, spend, budget_id)
           VALUES ('app-1', 'org-1', 4, 'base')"""
    )

    await _switch(database, "on")
    await _run_phase(database)
    await _run_phase(database)
    await _charge_customers(database, 0.5)
    moved: Final = await database.rows(CUSTOMER_MONEY)
    _ = await database.connection.execute(
        """UPDATE "LiteLLM_CustomerMemberTable" SET budget_override_expires_at = NOW() - INTERVAL '1 hour'"""
    )
    await _charge_customers(database, 0.5)
    expired: Final = await database.rows(CUSTOMER_MONEY)
    both_sides: Final = await entity_period_spend(database, APP_CUSTOMER_ORG, [("app-1", "org-1")])
    await _switch(database, "rolled_back")
    await _charge_customers(database, 0.5)
    await _run_phase(database)

    assert (moved, expired, both_sides, await database.rows(CUSTOMER_MONEY)) == (
        [
            {"row": "app org", "legacy": 0.0, "applied": 4.5, "budget_id": "base"},
            {"row": "member", "legacy": 0.0, "applied": 3.5, "budget_id": "raised"},
            {"row": "org", "legacy": 2.5, "applied": None, "budget_id": None},
        ],
        [
            {"row": "app org", "legacy": 0.0, "applied": 5.0, "budget_id": "base"},
            {"row": "member", "legacy": 0.0, "applied": 4.0, "budget_id": "base"},
            {"row": "org", "legacy": 3.0, "applied": None, "budget_id": None},
        ],
        {"5:app-1:org-1": 5.0},
        [
            {"row": "app org", "legacy": 5.5, "applied": 0.0, "budget_id": "base"},
            {"row": "member", "legacy": 4.5, "applied": 0.0, "budget_id": "base"},
            {"row": "org", "legacy": 3.5, "applied": None, "budget_id": None},
        ],
    )
