"""Pod-local queue of Lens session increments, drained by the spend-update job.

Each spend log that carries ``spend_logs_metadata.lens`` (an agent request with a
session id) adds to one ``LiteLLM_DailyLensSession`` row per session per UTC day.
The upsert only adds, so pods compose without reading first. Like the shadow-eval
funnel, a failed flush drops its batch, because a repeated increment is worse
than an undercount.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, loads_json_object
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.model_usage_rollup import utc_date_from_start_time

if TYPE_CHECKING:
    from litellm.proxy._types import SpendLogsPayload
    from litellm.proxy.utils import PrismaClient

COUNTERS: Final = (
    "edits",
    "lines_added",
    "lines_removed",
    "commits",
    "pushes",
    "test_runs",
    "test_failures",
    "prs_created",
)


@dataclass(frozen=True, slots=True)
class PushedBranch:
    repo: str
    branch: str
    first_at: str
    last_at: str


@dataclass(frozen=True, slots=True)
class LensSessionDay:
    date: str
    session_id: str
    root_session_id: str
    user_id: str
    team_id: str
    harness: str
    spend: float
    requests: int
    tokens: int
    counters: Mapping[str, int]
    pushed: Mapping[tuple[str, str], PushedBranch]
    first_seen: datetime
    last_seen: datetime


_pending: Final[dict[tuple[str, str], LensSessionDay]] = {}  # mutable-ok: module-level queue, single event loop

_COUNTER_VALUES: Final = ", ".join(f"${n}::bigint" for n in range(10, 10 + len(COUNTERS)))
_PUSHED_AT: Final = 10 + len(COUNTERS)

_UPSERT_SQL: Final = f"""
INSERT INTO "LiteLLM_DailyLensSession" AS t
    (date, session_id, root_session_id, user_id, team_id, harness, spend, requests, tokens,
     {", ".join(COUNTERS)}, pushed, first_seen, last_seen)
VALUES ($1, $2, $3, $4, $5, $6, $7::float8, $8::bigint, $9::bigint, {_COUNTER_VALUES},
        ${_PUSHED_AT}::jsonb, ${_PUSHED_AT + 1}::timestamp, ${_PUSHED_AT + 2}::timestamp)
ON CONFLICT (date, session_id) DO UPDATE SET
    root_session_id = CASE WHEN EXCLUDED.root_session_id <> EXCLUDED.session_id
                           THEN EXCLUDED.root_session_id ELSE t.root_session_id END,
    harness = CASE WHEN t.harness = '' THEN EXCLUDED.harness ELSE t.harness END,
    spend = t.spend + EXCLUDED.spend,
    requests = t.requests + EXCLUDED.requests,
    tokens = t.tokens + EXCLUDED.tokens,
    {", ".join(f"{name} = t.{name} + EXCLUDED.{name}" for name in COUNTERS)},
    pushed = (
        SELECT COALESCE(jsonb_agg(jsonb_build_object('repo', r, 'branch', b, 'at', a, 'last', l)), '[]'::jsonb)
        FROM (
            SELECT x->>'repo' AS r, x->>'branch' AS b, MIN(x->>'at') AS a, MAX(COALESCE(x->>'last', x->>'at')) AS l
            FROM jsonb_array_elements(t.pushed || EXCLUDED.pushed) AS x GROUP BY 1, 2
        ) merged
    ),
    first_seen = LEAST(t.first_seen, EXCLUDED.first_seen),
    last_seen = GREATEST(t.last_seen, EXCLUDED.last_seen),
    updated_at = CURRENT_TIMESTAMP
"""


def _lens_facts(metadata_json: str | None) -> Mapping[str, object] | None:
    metadata: Final = loads_json_object(metadata_json or "")
    spend_logs_metadata: Final = as_str_mapping(metadata.get("spend_logs_metadata")) if metadata else None
    return as_str_mapping(spend_logs_metadata.get("lens")) if spend_logs_metadata else None


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _counter_increments(events: Sequence[Mapping[str, object]]) -> Mapping[str, int]:
    kinds: Final = tuple(str(event.get("type")) for event in events)
    edits: Final = tuple(event for event in events if event.get("type") == "edit")
    tests: Final = tuple(event for event in events if event.get("type") == "test_run")
    return {
        "edits": len(edits),
        "lines_added": sum(_int(event.get("added")) for event in edits),
        "lines_removed": sum(_int(event.get("removed")) for event in edits),
        "commits": kinds.count("commit"),
        "pushes": kinds.count("push"),
        "test_runs": len(tests),
        "test_failures": sum(1 for event in tests if event.get("pass") is not True),
        "prs_created": kinds.count("pr_created"),
    }


def _pushes(events: Sequence[Mapping[str, object]], at: str) -> Mapping[tuple[str, str], PushedBranch]:
    pushes: Final = (event for event in events if event.get("type") == "push")
    return {
        (str(push.get("repo")), str(push.get("branch"))): PushedBranch(
            repo=str(push.get("repo")), branch=str(push.get("branch")), first_at=at, last_at=at
        )
        for push in pushes
    }


def _merged_pushes(
    current: Mapping[tuple[str, str], PushedBranch], new: Mapping[tuple[str, str], PushedBranch]
) -> Mapping[tuple[str, str], PushedBranch]:
    def merge(old: PushedBranch, fresh: PushedBranch) -> PushedBranch:
        return replace(old, first_at=min(old.first_at, fresh.first_at), last_at=max(old.last_at, fresh.last_at))

    both: Final = {key: merge(current[key], new[key]) for key in current.keys() & new.keys()}
    return {**current, **new, **both}


def _started_at(start_time: datetime | str) -> datetime | None:
    if isinstance(start_time, datetime):
        return start_time if start_time.tzinfo else start_time.replace(tzinfo=timezone.utc)
    try:
        parsed: Final = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def lens_session_day(payload: SpendLogsPayload) -> LensSessionDay | None:
    """The increment one spend log adds to its session's day, or None for a request with no Lens facts."""
    facts: Final = _lens_facts(payload["metadata"])
    session_id: Final = payload["session_id"]
    date: Final = utc_date_from_start_time(payload["startTime"])
    started: Final = _started_at(payload["startTime"])
    if facts is None or not session_id:
        return None
    if date is None or started is None:
        return None
    events: Final = tuple(
        event for item in as_object_list(facts.get("events")) or () if (event := as_str_mapping(item))
    )
    parent: Final = facts.get("parent_session_id")
    return LensSessionDay(
        date=date,
        session_id=session_id,
        root_session_id=parent if isinstance(parent, str) and parent else session_id,
        user_id=payload["user"] or "",
        team_id=payload["team_id"] or "",
        harness=str(facts.get("harness") or ""),
        spend=payload["spend"] or 0.0,
        requests=1,
        tokens=payload["total_tokens"] or 0,
        counters=_counter_increments(events),
        pushed=_pushes(events, started.isoformat()),
        first_seen=started,
        last_seen=started,
    )


def combine(current: LensSessionDay, new: LensSessionDay) -> LensSessionDay:
    return replace(
        current,
        root_session_id=new.root_session_id if new.root_session_id != new.session_id else current.root_session_id,
        harness=current.harness or new.harness,
        spend=current.spend + new.spend,
        requests=current.requests + new.requests,
        tokens=current.tokens + new.tokens,
        counters={name: current.counters.get(name, 0) + new.counters.get(name, 0) for name in COUNTERS},
        pushed=_merged_pushes(current.pushed, new.pushed),
        first_seen=min(current.first_seen, new.first_seen),
        last_seen=max(current.last_seen, new.last_seen),
    )


def pending_lens_session_rows() -> int:
    """Queue census for the drain triggers, so a Lens-only batch still wakes the spend job."""
    return len(_pending)


def record_lens_session_turn(payload: SpendLogsPayload) -> None:
    """Synchronous, so the read-modify-write cannot interleave with the flush's snapshot on the event loop."""
    day: Final = lens_session_day(payload)
    if day is None:
        return
    key: Final = (day.date, day.session_id)
    current: Final = _pending.get(key)
    _pending[key] = day if current is None else combine(current, day)


def _naive_utc_iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).replace(tzinfo=None).isoformat()


def _upsert_params(day: LensSessionDay) -> tuple[object, ...]:
    pushed: Final = [
        {"repo": push.repo, "branch": push.branch, "at": push.first_at, "last": push.last_at}
        for push in day.pushed.values()
    ]
    return (
        day.date,
        day.session_id,
        day.root_session_id,
        day.user_id,
        day.team_id,
        day.harness,
        day.spend,
        day.requests,
        day.tokens,
        *(day.counters.get(name, 0) for name in COUNTERS),
        json.dumps(pushed),
        _naive_utc_iso(day.first_seen),
        _naive_utc_iso(day.last_seen),
    )


async def flush_lens_session_rollup(prisma_client: PrismaClient) -> None:
    if not _pending:
        return
    batch: Final = tuple(_pending.values())
    _pending.clear()
    for day in batch:
        try:
            async with db_span("flush_lens_session_rollup", "LiteLLM_DailyLensSession"):
                await prisma_client.db.execute_raw(_UPSERT_SQL, *_upsert_params(day))
        except Exception as flush_err:  # noqa: BLE001  # drop this row's batch: a repeated increment is worse than an undercount
            verbose_proxy_logger.error(
                "Spend tracking - Lens session rollup flush failed for session %s on %s, dropped: %s",
                day.session_id,
                day.date,
                flush_err,
            )
    from litellm.proxy.spend_tracking.lens_pr_links import ensure_pr_link_sync

    ensure_pr_link_sync(prisma_client)
