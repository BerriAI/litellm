import json
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.proxy.db import lens_session_rollup
from litellm.proxy.db.lens_session_rollup import (
    COUNTERS,
    flush_lens_session_rollup,
    pending_lens_session_rows,
    record_lens_session_turn,
)


@pytest.fixture(autouse=True)
def _clean_queue():
    lens_session_rollup._pending.clear()
    yield
    lens_session_rollup._pending.clear()


def _payload(
    at: str, events: list[dict[str, object]], spend: float = 1.0, parent: str | None = None, session: str = "s1"
):
    lens: Final = {"v": 1, "harness": "claude-code", "events": events}
    return {
        "session_id": session,
        "spend": spend,
        "total_tokens": 10,
        "user": "u1",
        "team_id": "t1",
        "startTime": at,
        "metadata": json.dumps(
            {"spend_logs_metadata": {"lens": {**lens, "parent_session_id": parent} if parent else lens}}
        ),
    }


def test_turns_aggregate_per_session_day_and_merge_pushes():
    push: Final = {"type": "push", "repo": "acme/app", "branch": "feat/x"}
    record_lens_session_turn(_payload("2026-12-20T10:00:00Z", [push, {"type": "edit", "added": 3, "removed": 1}]))
    record_lens_session_turn(_payload("2026-12-20T11:00:00Z", [push, {"type": "test_run", "pass": False}], spend=2.0))
    record_lens_session_turn(_payload("2026-12-21T09:00:00Z", []))

    assert pending_lens_session_rows() == 2
    day: Final = lens_session_rollup._pending[("2026-12-20", "s1")]
    assert (day.spend, day.requests, day.tokens) == (3.0, 2, 20)
    assert day.counters == {
        **dict.fromkeys(COUNTERS, 0),
        "edits": 1,
        "lines_added": 3,
        "lines_removed": 1,
        "pushes": 2,
        "test_runs": 1,
        "test_failures": 1,
    }
    pushed: Final = day.pushed[("acme/app", "feat/x")]
    assert (pushed.first_at, pushed.last_at) == ("2026-12-20T10:00:00+00:00", "2026-12-20T11:00:00+00:00")


def test_requests_without_lens_facts_are_ignored():
    record_lens_session_turn({**_payload("2026-12-20T10:00:00Z", []), "metadata": "{}"})
    record_lens_session_turn({**_payload("2026-12-20T10:00:00Z", []), "session_id": None})
    assert pending_lens_session_rows() == 0


def test_child_session_keeps_its_parent_as_root():
    record_lens_session_turn(_payload("2026-12-20T10:00:00Z", [], parent="root", session="child"))
    assert lens_session_rollup._pending[("2026-12-20", "child")].root_session_id == "root"


@pytest.mark.asyncio
async def test_flush_upserts_once_per_row_and_clears():
    record_lens_session_turn(_payload("2026-12-20T10:00:00Z", [{"type": "push", "repo": "acme/app", "branch": "b"}]))
    prisma: Final = MagicMock()
    prisma.db.execute_raw = AsyncMock(return_value=1)
    with patch("litellm.proxy.spend_tracking.lens_pr_links.ensure_pr_link_sync") as ensure:
        await flush_lens_session_rollup(prisma)
    args: Final = prisma.db.execute_raw.await_args.args
    assert 'INSERT INTO "LiteLLM_DailyLensSession"' in args[0]
    assert args[1:3] == ("2026-12-20", "s1")
    assert json.loads(args[-3]) == [
        {"repo": "acme/app", "branch": "b", "at": "2026-12-20T10:00:00+00:00", "last": "2026-12-20T10:00:00+00:00"}
    ]
    assert args[-2:] == ("2026-12-20T10:00:00", "2026-12-20T10:00:00")
    assert pending_lens_session_rows() == 0
    ensure.assert_called_once_with(prisma)


@pytest.mark.asyncio
async def test_failed_flush_drops_the_row():
    record_lens_session_turn(_payload("2026-12-20T10:00:00Z", []))
    prisma: Final = MagicMock()
    prisma.db.execute_raw = AsyncMock(side_effect=RuntimeError("db down"))
    with patch("litellm.proxy.spend_tracking.lens_pr_links.ensure_pr_link_sync"):
        await flush_lens_session_rollup(prisma)
    assert pending_lens_session_rows() == 0
