from dataclasses import dataclass
from typing import Final

import pytest

from litellm.proxy.applied_budgets.state import MigrationState
from litellm.proxy.applied_budgets.store import (
    every_worker_follows,
    follow_and_report,
    followed_state,
    load_state,
    report_state,
    save_state,
)

COPYING: Final = MigrationState(mode="on", phase="copying_limits", cursor="user-5", run=3)


@dataclass(frozen=True, slots=True)
class FakeDatabase:
    rows: tuple[dict[str, object], ...] = ()
    changed: int = 0

    async def query_raw(self, query: str, *args: object) -> object:
        return list(self.rows)

    async def execute_raw(self, query: str, *args: object) -> int:
        return self.changed


async def test_a_database_with_no_stored_state_is_off() -> None:
    assert await load_state(FakeDatabase()) == MigrationState()


async def test_the_stored_state_is_read_back() -> None:
    row: Final = {"mode": "on", "phase": "copying_limits", "cursor": "user-5", "run": 3}
    assert await load_state(FakeDatabase(rows=(row,))) == COPYING


@pytest.mark.parametrize(("changed", "saved"), [(1, True), (0, False)])
async def test_a_save_reports_whether_the_stored_state_was_still_the_expected_one(changed: int, saved: bool) -> None:
    assert await save_state(FakeDatabase(changed=changed), expected=MigrationState(), new=COPYING) is saved


@pytest.mark.parametrize(("changed", "reported"), [(1, True), (0, False)])
async def test_a_worker_without_a_heartbeat_row_knows_its_report_was_lost(changed: int, reported: bool) -> None:
    assert await report_state(FakeDatabase(changed=changed), "worker-1", COPYING) is reported


@pytest.mark.parametrize(
    ("behind", "live", "follows"), [(0, 3, True), (1, 3, False), (0, 0, False)], ids=["all", "one behind", "none live"]
)
async def test_the_job_waits_for_every_live_worker(behind: int, live: int, follows: bool) -> None:
    database: Final = FakeDatabase(rows=({"behind": behind, "live": live},))
    assert await every_worker_follows(database, COPYING) is follows


@dataclass(frozen=True, slots=True)
class UnreachableDatabase:
    async def query_raw(self, query: str, *args: object) -> object:
        raise ConnectionError("database is down")

    async def execute_raw(self, query: str, *args: object) -> int:
        raise ConnectionError("database is down")


@dataclass(frozen=True, slots=True)
class Client:
    db: FakeDatabase | UnreachableDatabase


@dataclass(frozen=True, slots=True)
class ClientWithoutDatabase:
    @property
    def db(self) -> FakeDatabase:
        raise AttributeError("db")


async def test_a_worker_that_cannot_read_the_state_keeps_acting_on_the_last_one_it_read() -> None:
    row: Final = {"mode": "on", "phase": "copying_limits", "cursor": "user-5", "run": 3}
    try:
        await follow_and_report(Client(FakeDatabase(rows=(row,), changed=1)), "worker-1")
        await follow_and_report(Client(UnreachableDatabase()), "worker-1")
        await follow_and_report(ClientWithoutDatabase(), "worker-1")
        assert followed_state() == COPYING
    finally:
        await follow_and_report(Client(FakeDatabase()), "worker-1")
