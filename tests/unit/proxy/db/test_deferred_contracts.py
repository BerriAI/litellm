from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import pytest

from litellm.proxy.db.deferred_contract_steps import ContractStep
from litellm.proxy.db.deferred_contracts import (
    CENSUS_SQL,
    DEFAULT_QUIET_SECONDS,
    DeferredContracts,
    quiet_seconds,
)
from litellm.proxy.db.proxy_worker_heartbeat import PROXY_WORKER_LIVENESS_WINDOW_SECONDS

STEP = ContractStep(name="drop_old_shape", pending_sql="SELECT old_shape", statements=("DROP one", "DROP two"))
SETTLED = {"other_workers": 0, "unsettled_workers": 0, "same_workers": 2}


@dataclass
class _Db:
    census: dict[str, int] = field(default_factory=lambda: dict(SETTLED))
    old_shape_present: bool = True
    lock_free: bool = True
    fail_statement: str | None = None
    executed: list[str] = field(default_factory=list)
    probes: int = 0
    census_args: tuple[object, ...] = ()
    transactions: int = 0

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        if sql == STEP.pending_sql:
            self.probes += 1
            return [{"?column?": 1}] if self.old_shape_present else []
        if "pg_try_advisory_xact_lock" in sql:
            return [{"locked": self.lock_free}]
        if sql == CENSUS_SQL:
            self.census_args = args
            return [self.census]
        raise AssertionError(f"unexpected query: {sql}")

    async def execute_raw(self, sql: str, *args: object) -> int:
        if sql == self.fail_statement:
            raise RuntimeError("lock timeout")
        self.executed.append(sql)
        if sql == STEP.statements[-1]:
            self.old_shape_present = False
        return 0

    @asynccontextmanager
    async def tx(self, timeout: object = None) -> AsyncIterator["_Db"]:
        self.transactions += 1
        yield self


@dataclass
class _Prisma:
    db: _Db


def _applied(db: _Db) -> list[str]:
    return [sql for sql in db.executed if sql in STEP.statements]


@pytest.fixture(autouse=True)
def _default_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_CONTRACT_QUIET_SECONDS", raising=False)
    monkeypatch.delenv("LITELLM_DISABLE_AUTOMATIC_CONTRACT_MIGRATIONS", raising=False)


@pytest.mark.asyncio
async def test_step_runs_once_every_live_worker_has_settled_on_this_version():
    db = _Db()
    contracts = DeferredContracts(steps=(STEP,))
    await contracts.tick(_Prisma(db))
    assert _applied(db) == list(STEP.statements)
    assert not contracts.contract_pending(STEP.name)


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
async def test_step_waits_and_stays_pending(census: dict[str, int]):
    db = _Db(census=census)
    contracts = DeferredContracts(steps=(STEP,))
    await contracts.tick(_Prisma(db))
    assert db.executed == []
    assert db.transactions == 0
    assert contracts.contract_pending(STEP.name)


@pytest.mark.asyncio
async def test_census_uses_the_one_day_default_and_the_liveness_window():
    db = _Db()
    await DeferredContracts(steps=(STEP,)).tick(_Prisma(db))
    assert db.census_args[1:] == (DEFAULT_QUIET_SECONDS, PROXY_WORKER_LIVENESS_WINDOW_SECONDS)
    assert DEFAULT_QUIET_SECONDS == 24 * 60 * 60


@pytest.mark.asyncio
async def test_step_is_skipped_when_another_worker_holds_the_lock():
    db = _Db(lock_free=False)
    contracts = DeferredContracts(steps=(STEP,))
    await contracts.tick(_Prisma(db))
    assert db.executed == []
    assert contracts.contract_pending(STEP.name)


@pytest.mark.asyncio
async def test_a_failed_step_stays_pending_and_is_retried_once_the_backoff_has_passed():
    db = _Db(fail_statement=STEP.statements[0])
    contracts = DeferredContracts(steps=(STEP,), retry_after_failure_seconds=0)
    await contracts.tick(_Prisma(db))
    assert contracts.contract_pending(STEP.name)
    db.fail_statement = None
    await contracts.tick(_Prisma(db))
    assert _applied(db) == list(STEP.statements)
    assert not contracts.contract_pending(STEP.name)


@pytest.mark.asyncio
async def test_a_failed_step_is_not_run_again_on_the_next_heartbeat():
    db = _Db(fail_statement=STEP.statements[0])
    contracts = DeferredContracts(steps=(STEP,))
    await contracts.tick(_Prisma(db))
    db.fail_statement = None
    await contracts.tick(_Prisma(db))
    assert _applied(db) == []
    assert contracts.contract_pending(STEP.name)


@pytest.mark.asyncio
async def test_disabling_automatic_contracts_keeps_the_step_pending(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_DISABLE_AUTOMATIC_CONTRACT_MIGRATIONS", "true")
    db = _Db()
    contracts = DeferredContracts(steps=(STEP,))
    await contracts.tick(_Prisma(db))
    assert db.executed == []
    assert contracts.contract_pending(STEP.name)


@pytest.mark.asyncio
async def test_worker_stops_querying_once_no_step_is_pending():
    db = _Db(old_shape_present=False)
    contracts = DeferredContracts(steps=(STEP,))
    await contracts.tick(_Prisma(db))
    await contracts.tick(_Prisma(db))
    await contracts.tick(_Prisma(db))
    assert db.probes == 1
    assert db.executed == []


@pytest.mark.asyncio
async def test_a_failed_probe_keeps_the_last_known_answer():
    db = _Db()
    contracts = DeferredContracts(steps=(STEP,))
    await contracts.refresh(_Prisma(db))

    async def broken(sql: str, *args: object) -> list[dict[str, object]]:
        raise RuntimeError("db down")

    db.query_raw = broken  # pyright: ignore[reportAttributeAccessIssue]  # simulating an outage on the fake
    assert await contracts.refresh(_Prisma(db)) == frozenset({STEP.name})


def test_quiet_window_cannot_be_shorter_than_the_liveness_window(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_CONTRACT_QUIET_SECONDS", "5")
    assert quiet_seconds() == PROXY_WORKER_LIVENESS_WINDOW_SECONDS


@pytest.mark.asyncio
async def test_team_spend_upserts_name_the_wide_key_only_until_the_default_step_has_run():
    contracts = DeferredContracts()
    db = _Db()
    db.query_raw = _answering(present=True)  # pyright: ignore[reportAttributeAccessIssue]  # scripting the fake's probe
    await contracts.refresh(_Prisma(db))
    assert contracts.defaulted_key_columns("LiteLLM_DailyTeamSpend") == ("user_id", "ai_tool")
    assert contracts.defaulted_key_columns("LiteLLM_DailyUserSpend") == ()

    db.query_raw = _answering(present=False)  # pyright: ignore[reportAttributeAccessIssue]  # scripting the fake's probe
    await contracts.refresh(_Prisma(db))
    assert contracts.defaulted_key_columns("LiteLLM_DailyTeamSpend") == ()


def _answering(*, present: bool):
    async def query_raw(sql: str, *args: object) -> list[dict[str, object]]:
        return [{"?column?": 1}] if present else []

    return query_raw
