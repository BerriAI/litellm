import hashlib
import hmac
import json
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.proxy.spend_tracking import lens_pr_links
from litellm.proxy.spend_tracking.lens_pr_links import (
    Fetched,
    FetchFailed,
    LensSessionRow,
    LinkedPr,
    PullRequest,
    _signature_ok,
    credit_merged_prs,
    owner_repo,
    pick,
    sync,
    top_roots,
    webhook_branch,
)


def _t(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, tzinfo=timezone.utc)


def _pr(number: int, created: datetime, closed: datetime | None = None, merged: bool = False) -> PullRequest:
    return PullRequest(
        repo="acme/app",
        number=number,
        head="feat/x",
        title=None,
        state="merged" if merged else ("closed" if closed else "open"),
        created_at=created,
        merged_at=closed if merged else None,
        closed_at=closed,
        tickets=(),
    )


def test_owner_repo_takes_last_two_segments():
    assert owner_repo("github.com/acme/app.git") == "acme/app"


def test_pick_prefers_pr_open_at_push_time_else_next_opened():
    old: Final = _pr(1, _t(1), closed=_t(2))
    current: Final = _pr(2, _t(3))
    later: Final = _pr(3, _t(9))
    assert pick((old, current, later), _t(4)) == current
    assert pick((old, later), _t(4)) == later
    assert pick((old,), _t(4)) is None


def test_top_roots_follows_chains_and_survives_cycles():
    roots: Final = top_roots({"c": "b", "b": "a", "a": "a", "x": "y", "y": "x"})
    assert roots["c"] == "a"
    assert roots["x"] in {"x", "y"}


def _row(session: str, root: str, team: str, user: str, spend: float, prs: list[dict[str, object]]) -> LensSessionRow:
    return LensSessionRow.model_validate(
        {
            "date": "2026-12-20",
            "session_id": session,
            "root_session_id": root,
            "team_id": team,
            "user_id": user,
            "spend": spend,
            "prs": json.dumps(prs),
        }
    )


def test_merged_pr_is_credited_once_to_the_biggest_spender():
    merged: Final = {"repo": "acme/app", "number": 1, "state": "merged", "merged_at": "2026-12-21T00:00:00Z"}
    open_pr: Final = {"repo": "acme/app", "number": 2, "state": "open"}
    credits: Final = credit_merged_prs(
        (
            _row("root", "root", "t1", "alice", 1.0, [merged, open_pr]),
            _row("child", "root", "t2", "bob", 5.0, [merged, open_pr]),
            _row("other", "other", "t1", "alice", 1.0, []),
        )
    )
    assert set(credits.merged) == {("acme/app", 1)}
    assert credits.owner == {("acme/app", 1): ("t2", "bob")}


def test_blank_team_and_user_mean_none():
    row: Final = _row("s", "s", "", "", 1.0, [])
    assert (row.team_id, row.user_id, row.prs) == (None, None, ())


def test_webhook_branch_reads_pull_request_and_push_events():
    pr_event: Final = {"pull_request": {"head": {"ref": "feat/x", "repo": {"full_name": "fork/app"}}}}
    assert webhook_branch("pull_request", pr_event) == ("fork/app", "feat/x")
    assert webhook_branch("push", {"ref": "refs/heads/main", "repository": {"full_name": "acme/app"}}) == (
        "acme/app",
        "main",
    )
    assert webhook_branch("push", {"ref": "refs/tags/v1", "repository": {"full_name": "acme/app"}}) is None
    assert webhook_branch("issues", {}) is None


def test_signature_check():
    body: Final = b'{"a":1}'
    good: Final = "sha256=" + hmac.new(b"s3", body, hashlib.sha256).hexdigest()
    assert _signature_ok("s3", body, good)
    assert not _signature_ok("s3", body, "sha256=00")
    assert not _signature_ok("s3", body, None)


def _prisma(sessions: list[dict[str, str]], pushes: list[dict[str, str]]) -> MagicMock:
    prisma = MagicMock()
    prisma.db.query_raw = AsyncMock(side_effect=[sessions, pushes])
    prisma.db.execute_raw = AsyncMock(return_value=2)
    return prisma


@pytest.mark.asyncio
async def test_sync_writes_links_to_every_session_in_the_pushing_tree():
    prisma: Final = _prisma(
        [{"session_id": "root", "root_session_id": "root"}, {"session_id": "child", "root_session_id": "root"}],
        [
            {
                "session_id": "child",
                "repo": "github.com/acme/app",
                "branch": "feat/x",
                "at": "2026-12-04T00:00:00+00:00",
                "last": "2026-12-04T00:00:00+00:00",
            }
        ],
    )
    with (
        patch.object(lens_pr_links, "fetch_prs", AsyncMock(return_value=Fetched(prs=(_pr(5, _t(3)),)))),
        patch.object(lens_pr_links, "get_async_httpx_client", MagicMock()),
    ):
        report: Final = await sync(prisma)
    assert report.linked_prs == ["acme/app#5"]
    args: Final = prisma.db.execute_raw.await_args.args
    assert json.loads(args[1])[0]["number"] == 5
    assert sorted(args[2]) == ["child", "root"]


@pytest.mark.asyncio
async def test_sync_skips_a_tree_when_a_fetch_failed():
    prisma: Final = _prisma(
        [{"session_id": "s", "root_session_id": "s"}],
        [
            {
                "session_id": "s",
                "repo": "acme/app",
                "branch": "b",
                "at": "2026-12-04T00:00:00+00:00",
                "last": "2026-12-04T00:00:00+00:00",
            }
        ],
    )
    with (
        patch.object(lens_pr_links, "fetch_prs", AsyncMock(return_value=FetchFailed(error="boom"))),
        patch.object(lens_pr_links, "get_async_httpx_client", MagicMock()),
    ):
        report: Final = await sync(prisma)
    assert (report.trees_skipped, report.errors) == (1, ("boom",))
    prisma.db.execute_raw.assert_not_awaited()
