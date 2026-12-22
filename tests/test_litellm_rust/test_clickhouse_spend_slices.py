import os
import random
import time
import urllib.request
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
import pytest_asyncio

from litellm.proxy.spend_tracking import clickhouse_spend_logs
from litellm.proxy.spend_tracking.clickhouse_spend_logs import SpendLogListRequest, list_spend_logs, slices
from litellm.rust_bridge.clickhouse import (
    ClickHouseSpendStorage,
    SpendLogCount,
    SpendLogLookup,
    SpendLogPage,
    SpendLogPickedSessions,
    SpendLogSessionCount,
    SpendLogSessionPage,
    SpendStorageConfig,
)

_URL: Final = os.environ.get("CLICKHOUSE_SPEND_TEST_URL", "")
pytestmark = [
    pytest.mark.requires_rust_extension,
    pytest.mark.skipif(not _URL, reason="CLICKHOUSE_SPEND_TEST_URL names the ClickHouse server this test reads"),
]

_DAY_MS: Final = 86_400_000
_EPOCH: Final = datetime.fromtimestamp(0, tz=timezone.utc)
_SPAN_CALL_TYPES: Final = {"agent": ("asend_message",), "mcp": ("call_mcp_tool",)}
_Window = tuple[int, int]


def _statement(sql: str) -> None:
    with urllib.request.urlopen(urllib.request.Request(_URL, data=sql.encode()), timeout=30) as response:
        response.read()


@dataclass
class Recorded:
    """The real storage, recording the window of every page read. The windows are appended as the reads happen,
    because the order of the reads is what the tests check."""

    storage: ClickHouseSpendStorage
    page_reads: list[_Window] = field(default_factory=list)
    picked_reads: list[_Window] = field(default_factory=list)

    async def list_spend_logs(self, params: SpendLogPage, *, descending: bool) -> Sequence[Mapping[str, object]]:
        self.page_reads.append((params["start_ms"], params["end_ms"]))
        return await self.storage.list_spend_logs(params, descending=descending)

    async def count_spend_logs(self, params: SpendLogCount) -> Sequence[Mapping[str, object]]:
        return await self.storage.count_spend_logs(params)

    async def list_spend_log_sessions(
        self, params: SpendLogSessionPage, *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        self.page_reads.append((params["start_ms"], params["end_ms"]))
        return await self.storage.list_spend_log_sessions(params, descending=descending)

    async def list_picked_spend_log_sessions(self, params: SpendLogPickedSessions) -> Sequence[Mapping[str, object]]:
        self.picked_reads.append((params["start_ms"], params["end_ms"]))
        return await self.storage.list_picked_spend_log_sessions(params)

    async def count_spend_log_sessions(self, params: SpendLogSessionCount) -> Sequence[Mapping[str, object]]:
        return await self.storage.count_spend_log_sessions(params)

    async def spend_log_payload(self, params: SpendLogLookup) -> Sequence[Mapping[str, object]]:
        return await self.storage.spend_log_payload(params)


@dataclass(frozen=True)
class Seeded:
    storage: ClickHouseSpendStorage
    start_ms: int
    end_ms: int


def _moment(rng: random.Random, start_ms: int, end_ms: int) -> int:
    edges: Final = [slice_start for slice_start, _ in slices(start_ms, end_ms, end_ms, newest_first=True)]
    return rng.choice(
        (
            rng.choice(edges) + rng.choice((-1, 0, 1)),
            end_ms - rng.randrange(120_000),
            rng.randrange(start_ms - 60_000, end_ms + 60_000),
        )
    )


def _row(rng: random.Random, index: int, start_ms: int, end_ms: int) -> Mapping[str, object]:
    started: Final = _moment(rng, start_ms, end_ms)
    return {
        "request_id": f"req-{index}",
        "litellm_call_id": f"call-{index}",
        "call_type": rng.choice(("acompletion", "acompletion", "asend_message", "call_mcp_tool")),
        "api_key": rng.choice(("key-1", "key-2")),
        "team_id": rng.choice(("team-1", "team-2", "team-3")),
        "session_id": rng.choice(("", "", *(f"session-{number}" for number in range(40)))),
        "status": rng.choice(("success", "failure")),
        "model": rng.choice(("gpt", "claude")),
        "spend": rng.randrange(8) / 4,
        "total_tokens": rng.randrange(100),
        "start_time": started,
        "end_time": started + rng.randrange(1, 5_000),
    }


@pytest_asyncio.fixture
async def seeded() -> AsyncIterator[Seeded]:
    """400 requests around a one-day window, many on the bounds of its slices, a tenth of them stored twice."""
    database: Final = f"spend_test_{uuid.uuid4().hex}"
    end_ms: Final = int(time.time() * 1000) // 1000 * 1000 - 3_600_000
    start_ms: Final = end_ms - _DAY_MS
    rng: Final = random.Random(10593)
    rows: Final = [_row(rng, index, start_ms, end_ms) for index in range(400)]
    _statement(f"CREATE DATABASE {database}")
    try:
        storage: Final = ClickHouseSpendStorage(SpendStorageConfig(_URL, database))
        await storage.ensure_schema()
        await storage.insert_rows("spend_logs", rows)
        await storage.insert_rows("spend_logs", rows[::10])
        yield Seeded(storage, start_ms, end_ms)
    finally:
        _statement(f"DROP DATABASE IF EXISTS {database}")


async def _pages(
    seeded: Seeded, storage: Recorded, request: SpendLogListRequest, limit: int = 12
) -> Sequence[Mapping[str, object]]:
    """The request's page and, where it names a next page, the pages after it."""
    body: Final = await list_spend_logs(
        request, storage=storage, now=_EPOCH + timedelta(milliseconds=seeded.end_ms + _DAY_MS)
    )
    following: Final = body.get("next_session_cursor")
    if not isinstance(following, str) or limit == 1:
        return [body]
    after: Final = SpendLogListRequest(
        **{name: getattr(request, name) for name in SpendLogListRequest.__slots__ if name != "session_cursor"},
        session_cursor=following,
    )
    return [body, *await _pages(seeded, storage, after, limit - 1)]


@pytest.mark.parametrize("page", [1, 3])
@pytest.mark.parametrize("page_size", [5, 50])
@pytest.mark.parametrize("sort_order", ["desc", "asc"])
@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
@pytest.mark.asyncio
async def test_sliced_read_of_a_real_table_is_the_whole_window_read(
    monkeypatch: pytest.MonkeyPatch, seeded: Seeded, grouped: bool, sort_order: str, page_size: int, page: int
) -> None:
    request: Final = SpendLogListRequest(
        page=page,
        page_size=page_size,
        count_cap=30,
        start=_EPOCH + timedelta(milliseconds=seeded.start_ms),
        end=_EPOCH + timedelta(milliseconds=seeded.end_ms),
        sort_order=sort_order,
        group_by_session=grouped,
        span_call_types=_SPAN_CALL_TYPES,
    )
    whole: Final = (seeded.start_ms, seeded.end_ms)
    sliced: Final = Recorded(seeded.storage)
    in_slices: Final = await _pages(seeded, sliced, request)
    monkeypatch.setattr(clickhouse_spend_logs, "_FIRST_SLICE_MS", 2 * _DAY_MS)
    at_once: Final = Recorded(seeded.storage)
    assert in_slices == await _pages(seeded, at_once, request)
    assert in_slices[0]["data"] or page == 3
    assert set(at_once.page_reads) == {whole}
    assert set(at_once.picked_reads) <= {whole}
    assert (sliced.page_reads[0] == whole) == (grouped and sort_order == "asc")
    assert set(sliced.picked_reads) <= {whole}
    assert bool(sliced.picked_reads) == (grouped and bool(in_slices[0]["data"]))
