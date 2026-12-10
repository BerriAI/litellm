from typing import Final

import pytest

from litellm.proxy.db import baseline_accounting
from litellm.proxy.db.baseline_accounting import (
    BaselinePublication,
    DailyBaselineAttribution,
    DailyBaselineTarget,
)
from litellm.proxy.db.destructive_migrations import WIDE_TEAM_SPEND_KEY_COLUMNS, destructive_migration_runner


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
@pytest.mark.parametrize("wide_key", [True, False])
async def test_team_savings_adjustment_names_the_unique_key_that_is_live(
    monkeypatch: pytest.MonkeyPatch, wide_key: bool
):
    monkeypatch.setattr(destructive_migration_runner, "_wide_team_spend_key", wide_key)
    db: Final = _RecordingDatabase()

    await baseline_accounting._publish(db, (_team_savings_change(),))

    (team_upsert,) = (statement for statement in db.statements if '"LiteLLM_DailyTeamSpend"' in statement)
    conflict_target: Final = team_upsert.split("ON CONFLICT", 1)[1].split(")", 1)[0]
    assert all((f'"{column}"' in conflict_target) is wide_key for column in WIDE_TEAM_SPEND_KEY_COLUMNS)
