from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Final

import pytest

from litellm.proxy.db import baseline_accounting
from litellm.proxy.db.baseline_accounting import (
    BaselinePublication,
    DailyBaselineAttribution,
    DailyBaselineTarget,
)
from litellm.proxy.db.destructive_migrations import destructive_migration_runner

_NINE_COLUMN_KEY: Final = (
    "team_id",
    "date",
    "api_key",
    "model",
    "custom_llm_provider",
    "mcp_namespaced_tool_name",
    "endpoint",
    "user_id",
    "ai_tool",
)


class _RecordingDatabase:
    def __init__(self) -> None:
        self.statements: list[str] = []  # mutable-ok: a test double that records what was executed

    async def execute_raw(self, statement: str, *_values: object) -> int:
        self.statements.append(statement)
        return 1


def _team_savings_change() -> baseline_accounting._Change:
    return baseline_accounting._Change(
        request_id="request-1",
        publication=BaselinePublication(
            comparison_id="comparison-1", comparison_started_at=1.0, status="unknown", reason="test"
        ),
        api_key="hashed-key",
        session_id="session-1",
        router_name="router",
        baseline_model="baseline",
        covered_delta=1,
        actual_delta=1.0,
        savings_delta=0.5,
        daily=DailyBaselineAttribution(
            date="2026-12-01",
            api_key="hashed-key",
            targets=(DailyBaselineTarget(entity="team", entity_id="team-1"),),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retired_keys", "target"),
    [({"LiteLLM_DailyTeamSpend": _NINE_COLUMN_KEY}, _NINE_COLUMN_KEY), ({}, ("id",))],
    ids=["retired_key_left", "retired_key_dropped"],
)
async def test_team_savings_adjustment_arbitrates_on_the_key_that_is_live(
    monkeypatch: pytest.MonkeyPatch, retired_keys: dict[str, tuple[str, ...]], target: tuple[str, ...]
):
    monkeypatch.setattr(destructive_migration_runner, "_retired_keys", retired_keys)
    db: Final = _RecordingDatabase()

    await baseline_accounting._publish(db, (_team_savings_change(),))

    (team_upsert,) = (statement for statement in db.statements if '"LiteLLM_DailyTeamSpend"' in statement)
    conflict_target: Final = team_upsert.split("ON CONFLICT (", 1)[1].split(")", 1)[0]
    assert conflict_target == ", ".join(f'"{column}"' for column in target)


class _NineColumnKeyDatabase(_RecordingDatabase):
    in_transaction: bool = False

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        assert not self.in_transaction, "a read on the pool while the transaction holds a connection can starve"
        return [{"table_name": "LiteLLM_DailyTeamSpend", "key_columns": _NINE_COLUMN_KEY}] if "pg_index" in sql else []

    @asynccontextmanager
    async def tx(self, timeout: object = None) -> AsyncIterator["_NineColumnKeyDatabase"]:
        self.in_transaction = True
        try:
            yield self
        finally:
            self.in_transaction = False


@dataclass
class _Prisma:
    db: _NineColumnKeyDatabase


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "rechecked"),
    [
        ("there is no unique or exclusion constraint matching the ON CONFLICT specification", True),
        ("connection reset", False),
    ],
)
async def test_only_a_savings_write_rejected_for_its_key_rechecks_the_live_key(
    monkeypatch: pytest.MonkeyPatch, error: str, rechecked: bool
):
    monkeypatch.setattr(destructive_migration_runner, "_retired_keys", {})
    monkeypatch.setattr(destructive_migration_runner, "_finished", False)
    monkeypatch.setattr(destructive_migration_runner, "_pending", ())
    store: Final = baseline_accounting.BaselineAccountingStore.for_client(_Prisma(db=_NineColumnKeyDatabase()))

    with pytest.raises(RuntimeError):
        async with store.transaction():
            raise RuntimeError(error)

    assert bool(destructive_migration_runner.retired_key_columns("LiteLLM_DailyTeamSpend")) is rechecked
