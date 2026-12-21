import json
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.agent_endpoints import agent_commit
from litellm.proxy.agent_endpoints.agent_commit import with_decoded_json


def test_an_agents_json_reads_the_same_whether_a_query_returns_text_or_values() -> None:
    values: Final = {
        "agent_card_params": {"name": "a"},
        "litellm_params": {"k": [1]},
        "static_headers": {},
        "object_permission": {"agents": ["b"]},
        "identity": None,
    }
    stored: Final = {"agent_name": "a", "kill_switch": None}
    as_text: Final = {name: json.dumps(value) for name, value in values.items()}
    assert with_decoded_json({**stored, **as_text}) == with_decoded_json({**stored, **values}) == {**stored, **values}


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [0, 1, 3])
@pytest.mark.parametrize(
    "updated_by, expected", [("editor", "editor"), (" ", agent_commit.agent_history.BASELINE_ACTOR)]
)
async def test_backfilled_history_credits_the_saved_configuration(
    monkeypatch: pytest.MonkeyPatch, version: int, updated_by: str, expected: str
) -> None:
    tx: Final = MagicMock()
    row: Final = MagicMock(
        created_by="creator", updated_by=updated_by, updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )
    row.model_dump.return_value = {"agent_name": "demo"}
    tx.litellm_agentstable.find_unique = AsyncMock(return_value=row)
    monkeypatch.setattr(agent_commit, "_skips_history", lambda: False)
    monkeypatch.setattr(agent_commit.agent_history, "is_recorded", AsyncMock(return_value=False))
    record: Final = AsyncMock()
    monkeypatch.setattr(agent_commit.agent_history, "record", record)

    await agent_commit._record_previous(tx, "demo", version)

    record.assert_awaited_once()
    assert record.await_args.kwargs["actor"] == expected
    assert record.await_args.kwargs["saved_at"] == row.updated_at
