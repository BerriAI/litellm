from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import pytest

from litellm.proxy.db.destructive_migrations import (
    APPLIED_SQL,
    CENSUS_SQL,
    DEFAULT_QUIET_SECONDS,
    RECORD_SQL,
    WIDE_TEAM_SPEND_KEY_SQL,
    DestructiveMigration,
    DestructiveMigrationRunner,
    quiet_seconds,
)
from litellm.proxy.db.proxy_worker_heartbeat import PROXY_WORKER_LIVENESS_WINDOW_SECONDS

FIRST = DestructiveMigration(name="1_drop_old_column", statements=("DROP one", "DROP two"))
SECOND = DestructiveMigration(name="2_drop_old_table", statements=("DROP three",))
SETTLED = {"other_workers": 0, "unsettled_workers": 0, "same_workers": 2}


@dataclass
class _Db:
    census: dict[str, int] = field(default_factory=lambda: dict(SETTLED))
    recorded: list[str] = field(default_factory=list)
    wide_team_spend_key: bool = False
    lock_free: bool = True
    fail_statement: str | None = None
    executed: list[str] = field(default_factory=list)
    reads: int = 0
    census_args: tuple[object, ...] = ()
    transactions: int = 0

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        if sql == APPLIED_SQL:
            self.reads += 1
            return [{"migration_name": name} for name in self.recorded]
        if sql == WIDE_TEAM_SPEND_KEY_SQL:
            return [{"?column?": 1}] if self.wide_team_spend_key else []
        if "pg_try_advisory_xact_lock" in sql:
            return [{"locked": self.lock_free}]
        if sql == CENSUS_SQL:
            self.census_args = args
            return [self.census]
        raise AssertionError(f"unexpected query: {sql}")

    async def execute_raw(self, sql: str, *args: object) -> int:
        if sql == self.fail_statement:
            raise RuntimeError("lock timeout")
        if sql == RECORD_SQL:
            self.recorded.append(str(args[0]))
        elif sql.startswith("DROP"):
            self.executed.append(sql)
        return 0

    @asynccontextmanager
    async def tx(self, timeout: object = None) -> AsyncIterator["_Db"]:
        self.transactions += 1
        yield self


@dataclass
class _Prisma:
    db: _Db


@pytest.fixture(autouse=True)
def _default_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_DESTRUCTIVE_MIGRATION_QUIET_SECONDS", raising=False)
    monkeypatch.delenv("LITELLM_DISABLE_DESTRUCTIVE_MIGRATIONS", raising=False)
    monkeypatch.delenv("PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS", raising=False)


@pytest.mark.asyncio
async def test_a_file_runs_and_is_recorded_once_every_live_worker_has_settled_on_this_version():
    db = _Db()
    runner = DestructiveMigrationRunner(migrations=(FIRST,))
    await runner.tick(_Prisma(db))
    assert db.executed == list(FIRST.statements)
    assert db.recorded == [FIRST.name]


@pytest.mark.asyncio
async def test_files_run_in_order_one_per_tick_and_never_twice():
    db = _Db()
    runner = DestructiveMigrationRunner(migrations=(FIRST, SECOND))
    await runner.tick(_Prisma(db))
    assert db.recorded == [FIRST.name]
    await runner.tick(_Prisma(db))
    await runner.tick(_Prisma(db))
    assert db.executed == [*FIRST.statements, *SECOND.statements]
    assert db.recorded == [FIRST.name, SECOND.name]


@pytest.mark.asyncio
async def test_a_file_another_worker_already_recorded_is_not_run_again():
    db = _Db(recorded=[FIRST.name])
    await DestructiveMigrationRunner(migrations=(FIRST, SECOND)).tick(_Prisma(db))
    assert db.executed == list(SECOND.statements)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "census",
    [
        {"other_workers": 1, "unsettled_workers": 0, "same_workers": 2},
        {"other_workers": 0, "unsettled_workers": 1, "same_workers": 2},
        {"other_workers": 0, "unsettled_workers": 0, "same_workers": 0},
    ],
    ids=["another_version_is_live", "another_version_was_seen_recently", "no_worker_reports_this_version"],
)
async def test_a_file_waits_without_opening_a_transaction(census: dict[str, int]):
    db = _Db(census=census)
    await DestructiveMigrationRunner(migrations=(FIRST,)).tick(_Prisma(db))
    assert db.executed == []
    assert db.recorded == []
    assert db.transactions == 0


@pytest.mark.asyncio
async def test_census_uses_the_one_hour_default_and_the_liveness_window():
    db = _Db()
    await DestructiveMigrationRunner(migrations=(FIRST,)).tick(_Prisma(db))
    assert db.census_args[1:] == (DEFAULT_QUIET_SECONDS, PROXY_WORKER_LIVENESS_WINDOW_SECONDS)
    assert DEFAULT_QUIET_SECONDS == 60 * 60


@pytest.mark.asyncio
async def test_a_file_is_skipped_when_another_worker_holds_the_lock():
    db = _Db(lock_free=False)
    await DestructiveMigrationRunner(migrations=(FIRST,)).tick(_Prisma(db))
    assert db.executed == []
    assert db.recorded == []


@pytest.mark.asyncio
async def test_a_failed_file_is_not_recorded_and_is_retried_once_the_backoff_has_passed():
    db = _Db(fail_statement=FIRST.statements[1])
    runner = DestructiveMigrationRunner(migrations=(FIRST,), retry_after_failure_seconds=0)
    await runner.tick(_Prisma(db))
    assert db.recorded == []
    db.fail_statement = None
    await runner.tick(_Prisma(db))
    assert db.recorded == [FIRST.name]


@pytest.mark.asyncio
async def test_a_failed_file_is_not_run_again_on_the_next_heartbeat():
    db = _Db(fail_statement=FIRST.statements[0])
    runner = DestructiveMigrationRunner(migrations=(FIRST,))
    await runner.tick(_Prisma(db))
    db.fail_statement = None
    await runner.tick(_Prisma(db))
    assert db.executed == []
    assert db.recorded == []


@pytest.mark.asyncio
async def test_disabling_destructive_migrations_leaves_the_file_unrun(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_DISABLE_DESTRUCTIVE_MIGRATIONS", "true")
    db = _Db()
    await DestructiveMigrationRunner(migrations=(FIRST,)).tick(_Prisma(db))
    assert db.executed == []
    assert db.recorded == []


@pytest.mark.asyncio
async def test_worker_stops_querying_once_every_file_is_recorded():
    db = _Db(recorded=[FIRST.name])
    runner = DestructiveMigrationRunner(migrations=(FIRST,))
    await runner.tick(_Prisma(db))
    await runner.tick(_Prisma(db))
    await runner.tick(_Prisma(db))
    assert db.reads == 1


@pytest.mark.asyncio
async def test_a_failed_read_keeps_the_last_known_answer():
    db = _Db(wide_team_spend_key=True)
    runner = DestructiveMigrationRunner(migrations=(FIRST,))
    await runner.refresh(_Prisma(db))

    async def broken(sql: str, *args: object) -> list[dict[str, object]]:
        raise RuntimeError("db down")

    db.query_raw = broken  # pyright: ignore[reportAttributeAccessIssue]  # simulating an outage on the fake
    assert await runner.refresh(_Prisma(db)) == (FIRST,)
    assert runner.defaulted_key_columns("LiteLLM_DailyTeamSpend") == ("user_id", "ai_tool")


def test_quiet_window_cannot_be_shorter_than_the_liveness_window(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_DESTRUCTIVE_MIGRATION_QUIET_SECONDS", "5")
    assert quiet_seconds() == PROXY_WORKER_LIVENESS_WINDOW_SECONDS


def test_quiet_window_expands_for_a_longer_heartbeat_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS", "1800")
    assert quiet_seconds() == 5400


@pytest.mark.asyncio
async def test_team_spend_upserts_name_the_wide_key_only_while_that_key_is_on_the_table():
    runner = DestructiveMigrationRunner(migrations=(FIRST,))
    db = _Db(wide_team_spend_key=True)
    await runner.refresh(_Prisma(db))
    assert runner.defaulted_key_columns("LiteLLM_DailyTeamSpend") == ("user_id", "ai_tool")
    assert runner.defaulted_key_columns("LiteLLM_DailyUserSpend") == ()

    db.wide_team_spend_key = False
    await runner.refresh(_Prisma(db))
    assert runner.defaulted_key_columns("LiteLLM_DailyTeamSpend") == ()


@pytest.mark.asyncio
async def test_team_spend_upserts_name_the_narrow_key_on_a_database_that_never_had_the_wide_one():
    runner = DestructiveMigrationRunner(migrations=(FIRST,))
    await runner.refresh(_Prisma(_Db()))
    assert runner.defaulted_key_columns("LiteLLM_DailyTeamSpend") == ()
