import itertools
import json
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import pytest
from psycopg import sql
from pydantic import BaseModel, ConfigDict, Field

from litellm.proxy.spend_tracking.session_page import read_session_page
from litellm.proxy.spend_tracking.spend_management_endpoints import _fetch_session_representatives
from litellm.proxy.utils import PrismaClient
from litellm.repositories.rows import SpendLogRowsRepository
from litellm.repositories.spend_log_filters import SpendLogFilters
from tests.integration._support.client import Gateway
from tests.integration._support.database import private_spend_schema, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database

_URL: Final = "/spend/logs/ui"
_WINDOW_SECONDS: Final = 3600


@dataclass(frozen=True, slots=True)
class _Row:
    request: str
    session: str | None
    api_key: str
    second: int
    status: str = "success"
    model: str = "m-a"
    spend: float = 0.0


_ROWS: Final = (
    _Row("z1", "z", "key-1", -1),
    _Row("a1", "a", "key-1", 10, spend=0.10),
    _Row("a2", "a", "key-1", 50, spend=0.10),
    _Row("b1", "b", "key-1", 20, model="m-b", spend=0.05),
    _Row("b2", "b", "key-1", 60, spend=0.05),
    _Row("b3", "b", "key-1", 30, spend=0.05),
    _Row("c1", "c", "key-2", 60, spend=0.12),
    _Row("d1", "b", "key-2", 40, model="m-b", spend=0.04),
    _Row("e1", None, "key-1", 55, model="m-b", spend=0.11),
    _Row("f1", "", "key-1", 45, spend=0.035),
    _Row("g1", "g", "key-3", 5, status="failure", spend=0.01),
    _Row("g2", "g", "key-3", 15, status="failure", spend=0.01),
    *(_Row(f"h{second - 69}", "h", "key-1", second, spend=0.03) for second in range(70, 76)),
    _Row("i1", "i", "key-3", 35, status="failure", spend=0.06),
    _Row("i2", "i", "key-3", _WINDOW_SECONDS + 1, spend=0.10),
)
_NEWEST_FIRST: Final = (
    ("h", "key-1"),
    ("c", "key-2"),
    ("b", "key-1"),
    ("e1", "key-1"),
    ("a", "key-1"),
    ("f1", "key-1"),
    ("b", "key-2"),
    ("i", "key-3"),
    ("g", "key-3"),
)
_COSTLIEST_FIRST: Final = (
    (("a", "key-1"), 0.20),
    (("h", "key-1"), 0.18),
    (("i", "key-3"), 0.16),
    (("b", "key-1"), 0.15),
    (("c", "key-2"), 0.12),
    (("e1", "key-1"), 0.11),
    (("b", "key-2"), 0.04),
    (("f1", "key-1"), 0.035),
    (("g", "key-3"), 0.02),
)


class _LogRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    session_id: str | None
    api_key: str
    spend: float
    session_total_count: int
    session_total_spend: float | None = None

    @property
    def shown_cost(self) -> float:
        return self.spend if self.session_total_spend is None else self.session_total_spend


class _Page(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_LogRow, ...]
    total: int
    total_is_capped: bool
    has_more: bool
    next_session_cursor: str | None


@dataclass(frozen=True, slots=True)
class _Seeded:
    prefix: str
    window: Mapping[str, str]

    def session(self, row: _LogRow) -> tuple[str, str]:
        key: Final = row.session_id or row.request_id
        assert key.startswith(self.prefix), key
        return key.removeprefix(self.prefix), row.api_key


@pytest.fixture
def seeded(gateway: Gateway) -> Iterator[_Seeded]:
    prefix: Final = f"sess{uuid.uuid4().hex[:12]}-"
    start: Final = datetime(1900, 1, 1) + timedelta(days=int(prefix[4:16], 16) % 200000)
    rows: Final = [
        {
            "request_id": f"{prefix}{row.request}",
            "session_id": None if row.session is None else f"{prefix}{row.session}" if row.session else "",
            "api_key": row.api_key,
            "start_time": (start + timedelta(seconds=row.second)).isoformat(),
            "status": row.status,
            "model": row.model,
            "spend": row.spend,
        }
        for row in _ROWS
    ]
    with gateway.scenario() as scenario:
        scenario.cleanups.callback(
            write_rows, 'DELETE FROM "LiteLLM_SpendLogs" WHERE request_id LIKE %s', (f"{prefix}%",)
        )
        write_rows(
            'INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, api_key, "startTime", "endTime", model, '
            "session_id, status, spend) SELECT request_id, 'acompletion', api_key, start_time, start_time, model, "
            "session_id, status, spend FROM jsonb_to_recordset(%s::jsonb) AS seeded(request_id text, session_id text, "
            "api_key text, start_time timestamp, status text, model text, spend double precision)",
            (json.dumps(rows),),
        )
        yield _Seeded(
            prefix,
            {
                "start_date": f"{start:%Y-%m-%d %H:%M:%S}",
                "end_date": f"{start + timedelta(seconds=_WINDOW_SECONDS):%Y-%m-%d %H:%M:%S}",
                "group_by_session": "true",
            },
        )


def _page(gateway: Gateway, seeded: _Seeded, params: Mapping[str, str]) -> _Page:
    return _Page.model_validate(gateway.get(_URL, {**seeded.window, **params}))


def _cursor_walk(gateway: Gateway, seeded: _Seeded, params: Mapping[str, str], number: int = 1) -> tuple[_Page, ...]:
    page: Final = _page(gateway, seeded, {**params, "page_size": "2", "page": str(number)})
    if page.next_session_cursor is None or number > len(_NEWEST_FIRST):
        return (page,)
    following: Final = {**params, "session_cursor": page.next_session_cursor}
    return (page, *_cursor_walk(gateway, seeded, following, number + 1))


def _rows(pages: tuple[_Page, ...]) -> Iterator[_LogRow]:
    return itertools.chain.from_iterable(page.data for page in pages)


def _sessions(seeded: _Seeded, pages: tuple[_Page, ...]) -> tuple[tuple[str, str], ...]:
    return tuple(seeded.session(row) for row in _rows(pages))


def test_cursor_pages_show_every_session_once_newest_first_with_its_newest_row(
    gateway: Gateway, seeded: _Seeded
) -> None:
    pages: Final = _cursor_walk(gateway, seeded, {})
    assert _sessions(seeded, pages) == _NEWEST_FIRST
    assert [(page.total, page.total_is_capped) for page in pages] == [(9, False)] * 5
    assert [page.has_more for page in pages] == [True, True, True, True, False]
    representatives: Final = tuple(
        (row.request_id.removeprefix(seeded.prefix), row.session_total_count) for row in _rows(pages)
    )
    assert representatives == (
        ("h6", 6),
        ("c1", 1),
        ("b2", 3),
        ("e1", 1),
        ("a2", 2),
        ("f1", 1),
        ("d1", 1),
        ("i1", 2),
        ("g2", 2),
    )


@pytest.mark.parametrize(
    "sort_order, expected",
    [("desc", _NEWEST_FIRST), ("asc", tuple(reversed(_NEWEST_FIRST)))],
    ids=["newest-first", "oldest-first"],
)
def test_numbered_pages_show_the_same_sessions_as_the_cursor_walk(
    gateway: Gateway, seeded: _Seeded, sort_order: str, expected: tuple[tuple[str, str], ...]
) -> None:
    pages: Final = tuple(
        _page(gateway, seeded, {"page_size": "2", "page": str(number), "sort_order": sort_order})
        for number in range(1, 7)
    )
    assert _sessions(seeded, pages) == expected
    assert [len(page.data) for page in pages] == [2, 2, 2, 2, 1, 0]
    assert [page.has_more for page in pages] == [True, True, True, True, False, False]
    assert {page.total for page in pages} == {len(expected)}


def test_failure_filter_keeps_only_sessions_whose_outcome_failed(gateway: Gateway, seeded: _Seeded) -> None:
    pages: Final = _cursor_walk(gateway, seeded, {"status_filter": "failure"})
    assert _sessions(seeded, pages) == (("i", "key-3"), ("g", "key-3"))
    assert pages[0].total == 2


def test_model_filter_ranks_each_session_by_its_matching_rows_only(gateway: Gateway, seeded: _Seeded) -> None:
    pages: Final = _cursor_walk(gateway, seeded, {"model": "m-b"})
    assert _sessions(seeded, pages) == (("e1", "key-1"), ("b", "key-2"), ("b", "key-1"))
    assert tuple(row.request_id.removeprefix(seeded.prefix) for row in _rows(pages)) == ("e1", "d1", "b1")
    assert pages[0].total == 3


@pytest.mark.parametrize(
    "sort_order, expected",
    [("desc", _COSTLIEST_FIRST), ("asc", tuple(reversed(_COSTLIEST_FIRST)))],
    ids=["costliest-first", "cheapest-first"],
)
def test_cost_sort_ranks_each_session_by_the_total_its_row_shows(
    gateway: Gateway, seeded: _Seeded, sort_order: str, expected: tuple[tuple[tuple[str, str], float], ...]
) -> None:
    params: Final = {**seeded.window, "page": "1", "page_size": "50", "sort_by": "spend", "sort_order": sort_order}
    rows: Final = tuple(_LogRow.model_validate(row) for row in gateway.get(_URL, params)["data"])
    assert tuple(seeded.session(row) for row in rows) == tuple(session for session, _ in expected)
    assert [row.shown_cost for row in rows] == pytest.approx([total for _, total in expected])


_COPIED_ROWS: Final = 20_000
_COPY_START: Final = datetime(2000, 1, 1, tzinfo=UTC)
_COPY_FILTERS: Final = SpendLogFilters(unrestricted=True, start=_COPY_START, end=_COPY_START + timedelta(days=1))


def _generated_sessions(rows_per_session: int) -> tuple[sql.SQL, tuple[object, ...]]:
    """`_COPIED_ROWS` rows a second apart in sessions of `rows_per_session` rows, a one-row session keyed by request_id."""
    return sql.SQL(
        'INSERT INTO {table} (request_id, call_type, api_key, "startTime", "endTime", session_id) '
        "SELECT 'r' || n, 'acompletion', 'key-1', moment, moment, "
        "CASE WHEN %s > 1 THEN 's' || (n - 1) / %s END FROM generate_series(1, %s) n, "
        "LATERAL (SELECT %s::timestamp + n * INTERVAL '1 second' AS moment) seconds"
    ), (rows_per_session, rows_per_session, _COPIED_ROWS, _COPY_START.replace(tzinfo=None))


def _sessions_tied_at_the_newest_moment() -> tuple[sql.SQL, tuple[object, ...]]:
    """`_generated_sessions(1)` plus thirty one-row sessions sharing a newer moment, inserted and keyed against session
    order so a read cut inside the tie misses the sessions that rank first."""
    start: Final = _COPY_START.replace(tzinfo=None)
    return sql.SQL(
        'INSERT INTO {table} (request_id, call_type, api_key, "startTime", "endTime", session_id) '
        "SELECT request_id, 'acompletion', 'key-1', moment, moment, session_id FROM ("
        "SELECT n AS ordinal, 'r' || n AS request_id, %s::timestamp + n * INTERVAL '1 second' AS moment, "
        "NULL AS session_id FROM generate_series(1, %s) n UNION ALL "
        "SELECT %s + 30 - n, 't' || lpad((29 - n)::text, 2, '0'), %s::timestamp + %s * INTERVAL '1 second', "
        "'s' || lpad(n::text, 2, '0') FROM generate_series(0, 29) n) seeded ORDER BY ordinal"
    ), (start, _COPIED_ROWS, _COPIED_ROWS, start, _COPIED_ROWS + 1)


@dataclass(frozen=True, slots=True)
class _Call:
    session: str
    call_type: str
    status: str | None
    second: int


def _calls(calls: tuple[_Call, ...]) -> tuple[sql.SQL, tuple[object, ...]]:
    """One row per call, `second` seconds into the window, ending a second later."""
    seeded: Final = tuple(
        {
            "request_id": f"{call.session}-{call.second}",
            "call_type": call.call_type,
            "session_id": call.session,
            "status": call.status,
            "start_time": (_COPY_START + timedelta(seconds=call.second)).replace(tzinfo=None).isoformat(),
        }
        for call in calls
    )
    return sql.SQL(
        'INSERT INTO {table} (request_id, call_type, api_key, "startTime", "endTime", session_id, status) '
        "SELECT request_id, call_type, 'key-1', start_time, start_time + INTERVAL '1 second', session_id, status "
        "FROM jsonb_to_recordset(%s::jsonb) AS calls(request_id text, call_type text, session_id text, status text, "
        "start_time timestamp)"
    ), (json.dumps(seeded),)


@asynccontextmanager
async def _spend_logs_copy(insert: sql.SQL, args: tuple[object, ...]) -> AsyncIterator[PrismaClient]:
    with private_spend_schema() as (setup, schema, url):
        table: Final = sql.Identifier(schema, "LiteLLM_SpendLogs")
        setup.execute(insert.format(table=table), args)
        setup.execute(sql.SQL("ANALYZE {}").format(table))
        async with connected_proxy_database(url) as database:
            yield database


class _PlanNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    relation_name: str | None = Field(default=None, alias="Relation Name")
    actual_rows: float = Field(alias="Actual Rows")
    rows_removed_by_filter: float = Field(default=0, alias="Rows Removed by Filter")
    actual_loops: int = Field(alias="Actual Loops")
    plans: tuple["_PlanNode", ...] = Field(default=(), alias="Plans")

    def spend_log_rows_scanned(self) -> int:
        own: Final = (
            (self.actual_rows + self.rows_removed_by_filter) * self.actual_loops
            if self.relation_name == "LiteLLM_SpendLogs"
            else 0
        )
        return round(own) + sum(child.spend_log_rows_scanned() for child in self.plans)


class _Explained(BaseModel):
    model_config = ConfigDict(frozen=True)

    plan: _PlanNode = Field(alias="Plan")


async def _rows_scanned(
    database: PrismaClient,
    statement: Literal["count_filtered_logs", "filtered_logs", "session_representatives", "scan_log_sessions"],
    *args: object,
) -> int:
    directory: Final = Path(__file__).resolve().parents[3] / "litellm/rust/crates/repositories/src/spend_log/queries"
    query: Final = (directory / f"{statement}.sql").read_text(encoding="utf-8")
    params: Final = (*_COPY_FILTERS.predicates(), *_COPY_FILTERS.scope(), *args)
    explain: Final = sql.SQL("EXPLAIN (ANALYZE, FORMAT JSON) EXECUTE spend_page({})").format(
        sql.SQL(", ").join(sql.Literal(value) for value in params)
    )
    async with database.writer_db.tx() as tx:
        await tx.execute_raw(f"PREPARE spend_page AS {query}")
        try:
            rows: Final = await tx.query_raw(explain.as_string())
            return _Explained.model_validate(rows[0]["QUERY PLAN"][0]).plan.spend_log_rows_scanned()
        finally:
            await tx.execute_raw("DEALLOCATE spend_page")


@pytest.mark.parametrize("count_only", [True, False])
async def test_a_bounded_page_does_not_scan_all_matching_calls(count_only: bool) -> None:
    async with _spend_logs_copy(*_generated_sessions(1)) as database:
        logs: Final = SpendLogRowsRepository(database)
        if count_only:
            assert await logs.count_filtered_logs(_COPY_FILTERS, False, 11) == 11
            assert await _rows_scanned(database, "count_filtered_logs", False, 11) == 11
        else:
            rows: Final = await logs.filtered_logs(_COPY_FILTERS, "startTime", True, 11, 0)
            assert [row["request_id"] for row in rows] == [f"r{_COPIED_ROWS - n}" for n in range(11)]
            assert await _rows_scanned(database, "filtered_logs", "startTime", True, 11, 0) == 11


@pytest.mark.parametrize(
    "rows_per_session, page, newest_session, rows_scanned_per_read, total",
    [
        pytest.param(1, 1, ("r", 20_000), (102,), (100, True), id="first-page"),
        pytest.param(1, 3, ("r", 19_980), (102,), (100, True), id="third-page"),
        pytest.param(10, 1, ("s", 1_999), (102, 1_171), (100, True), id="second-read-sized-by-the-first-reads-density"),
        pytest.param(100, 1, ("s", 199), (102, 6_439, 12_878), (100, True), id="third-read-at-least-doubled"),
        pytest.param(1_000, 1, ("s", 19), (102, 12_878, 20_000), (20, False), id="last-read-runs-out-of-rows"),
    ],
)
async def test_a_newest_first_page_scans_only_the_rows_its_reads_ask_for(
    rows_per_session: int,
    page: int,
    newest_session: tuple[str, int],
    rows_scanned_per_read: tuple[int, ...],
    total: tuple[int, bool],
) -> None:
    async with _spend_logs_copy(*_generated_sessions(rows_per_session)) as database:
        session_page: Final = await read_session_page(
            database,
            filters=_COPY_FILTERS,
            page=page,
            page_size=10,
            sort_desc=True,
            session_cursor=None,
            cap=100,
        )
        prefix, newest = newest_session
        assert tuple(session.key for session in session_page.sessions) == tuple(
            f"{prefix}{newest - n}" for n in range(10)
        )
        assert (session_page.total, session_page.total_is_capped) == total
        for size in rows_scanned_per_read:
            assert (
                await _rows_scanned(database, "scan_log_sessions", size, None, None, None, True, 11, (page - 1) * 10)
                == size
            )


async def test_a_page_cut_inside_a_tie_reads_on_until_the_tie_is_whole() -> None:
    async with _spend_logs_copy(*_sessions_tied_at_the_newest_moment()) as database:
        session_page: Final = await read_session_page(
            database,
            filters=_COPY_FILTERS,
            page=1,
            page_size=5,
            sort_desc=True,
            session_cursor=None,
            cap=10,
        )
        assert tuple(session.key for session in session_page.sessions) == ("s29", "s28", "s27", "s26", "s25")
        for size in (12, 24, 48):
            assert await _rows_scanned(database, "scan_log_sessions", size, None, None, None, True, 6, 0) == size


async def test_a_pages_representatives_are_found_by_session_not_by_scanning_the_window() -> None:
    async with _spend_logs_copy(*_generated_sessions(rows_per_session=10)) as database:
        representatives: Final = await _fetch_session_representatives(
            prisma_client=database,
            filters=_COPY_FILTERS,
            session_keys=(("s1999", "key-1"), ("s1998", "key-1")),
        )
        assert tuple(row["request_id"] for row in representatives) == ("r20000", "r19990")
        assert await _rows_scanned(database, "session_representatives", ["s1999", "s1998"], ["key-1", "key-1"]) == 20


async def test_a_page_number_far_past_the_cap_shows_no_session() -> None:
    async with _spend_logs_copy(*_generated_sessions(rows_per_session=1)) as database:
        session_page: Final = await read_session_page(
            database,
            filters=_COPY_FILTERS,
            page=9_300_000_000_000_000,
            page_size=1000,
            sort_desc=True,
            session_cursor=None,
            cap=100,
        )
        assert (session_page.sessions, session_page.total, session_page.total_is_capped) == ((), 100, True)


_OUTCOME_CALLS: Final = (
    _Call("agent", "asend_message", "failure", 10),
    _Call("agent", "acompletion", "success", 20),
    _Call("mcp", "acompletion", "failure", 5),
    _Call("mcp", "call_mcp_tool", "success", 30),
    _Call("unknown", "acompletion", None, 40),
    _Call("failed", "acompletion", "success", 1),
    _Call("failed", "acompletion", "failure", 50),
    _Call("recovered", "acompletion", "failure", 2),
    _Call("recovered", "acompletion", "success", 45),
)


@pytest.mark.parametrize(
    "status, expected",
    [("failure", ("failed", "mcp", "agent")), ("success", ("recovered", "unknown"))],
)
async def test_a_status_filter_keeps_sessions_whose_representative_call_has_that_status(
    status: str, expected: tuple[str, ...]
) -> None:
    """An agent message stands for its session, then the newest call that is not an MCP tool call, and a missing status
    counts as success. The page stays ordered by each session's newest call."""
    async with _spend_logs_copy(*_calls(_OUTCOME_CALLS)) as database:
        session_page: Final = await read_session_page(
            database,
            filters=_COPY_FILTERS.model_copy(update={"session_status": status}),
            page=1,
            page_size=10,
            sort_desc=True,
            session_cursor=None,
            cap=100,
        )
        assert tuple(session.key for session in session_page.sessions) == expected
        assert (session_page.total, session_page.total_is_capped) == (len(expected), False)


def _mixed_logs() -> tuple[sql.SQL, tuple[object, ...]]:
    return sql.SQL(
        """
        INSERT INTO {table} (
            request_id, call_type, api_key, "startTime", "endTime", "completionStartTime",
            session_id, status, model, total_tokens, spend, request_duration_ms, cache_hit, litellm_call_id, metadata
        )
        SELECT id, kind, 'owner', origin + started * INTERVAL '1 second',
               origin + ended * INTERVAL '1 second', origin + first * INTERVAL '1 second',
               session_id, status, model, tokens, cost, duration, hit, call_id,
               jsonb_build_object('used_client_oauth_token', hit = 'TRUE',
                   'error_information', jsonb_build_object('error_code', '429', 'error_message', message))
        FROM (VALUES
            ('a','asend_message',0,9,4,'run%%_1','failure','z',10,2,800,'TRUE','other','retry 1%%'),
            ('b','asend_message',1,6,2,'run%%_1','success','a',30,1,NULL,'False','a','retry 10'),
            ('c','acompletion',2,8,8,'runXX1',NULL,'m',20,3,3000,NULL,'else','retry 12'),
            ('d','call_mcp_tool',3,4,4,'runXX1','failure','a',0,0,NULL,'False','tool',''),
            ('archived','acompletion',-20,-19,-19,'old','success','a',0,0,NULL,'False','old',''),
            ('outside','acompletion',-15,-14,-14,'archived','success','a',0,0,NULL,'False','old','')
        ) AS calls(id, kind, started, ended, first, session_id, status, model, tokens, cost,
                   duration, hit, call_id, message)
        CROSS JOIN (SELECT %s::timestamp AS origin) AS clock
        """
    ), (_COPY_START.replace(tzinfo=None),)


@pytest.mark.parametrize(
    "column, ascending, descending",
    (
        ("startTime", "abc", "cba"),
        ("endTime", "bca", "acb"),
        ("model", "bca", "acb"),
        ("spend", "bac", "cab"),
        ("total_tokens", "acb", "bca"),
        ("request_duration_ms", "acb", "bca"),
        ("ttft_ms", "bac", "abc"),
    ),
)
async def test_a_sorted_log_page_keeps_missing_stream_latencies_last(
    column: str, ascending: str, descending: str
) -> None:
    async with _spend_logs_copy(*_mixed_logs()) as database:
        rows: Final = SpendLogRowsRepository(database)
        filters: Final = _COPY_FILTERS.model_copy(update={"min_spend": 1.0})
        for reverse, expected in ((False, ascending), (True, descending)):
            page: Final = await rows.filtered_logs(filters, column, reverse, 3, 0)
            assert tuple(row["request_id"] for row in page) == tuple(expected)
            assert {row["request_id"]: row["request_duration_ms"] for row in page} == {"a": 800, "b": 5000, "c": 3000}


@pytest.mark.parametrize(
    "changes, expected",
    (
        ({"scope_keys": ()}, ()),
        ({"organization_ids": ()}, ()),
        ({"excluded_keys": ("owner",)}, ()),
        ({"span_type": "mcp"}, ("d",)),
        ({"span_type": "agent", "cache_hit": False}, ("b",)),
        ({"row_status": "success", "cache_hit": False}, ("c", "b")),
        ({"session_pattern": r"%run\%\_%"}, ("b", "a")),
        ({"error_pattern": r"%1\%%", "error_code": "429"}, ("a",)),
        ({"used_client_oauth_token": True}, ("a",)),
        ({"search": "archived"}, ()),
        ({"search": "archived", "search_all_dates": True}, ("archived",)),
        ({"search": "archived", "search_all_dates": True, "scope_keys": ()}, ()),
        ({"request_id": "a"}, ("a", "b")),
    ),
)
async def test_a_page_and_its_count_apply_the_same_search_and_visibility_rules(
    changes: Mapping[str, object], expected: tuple[str, ...]
) -> None:
    async with _spend_logs_copy(*_mixed_logs()) as database:
        rows: Final = SpendLogRowsRepository(database)
        filters: Final = _COPY_FILTERS.model_copy(update=changes)
        page: Final = await rows.filtered_logs(filters, "startTime", True, 10, 0)
        assert tuple(row["request_id"] for row in page) == expected
        assert await rows.count_filtered_logs(filters, False, 11) == len(expected)


async def test_a_session_shows_the_last_completed_agent_or_the_newest_non_tool_call() -> None:
    async with _spend_logs_copy(*_mixed_logs()) as database:
        selected: Final = await _fetch_session_representatives(
            database, _COPY_FILTERS, (("runXX1", "owner"), ("run%_1", "owner"), ("runXX1", "another"))
        )
        assert tuple((row["request_id"], row["status"]) for row in selected) == (("c", None), ("a", "failure"))


async def test_a_cursor_keeps_the_status_filter_and_orders_by_last_activity() -> None:
    async with _spend_logs_copy(*_calls(_OUTCOME_CALLS)) as database:
        filters: Final = _COPY_FILTERS.model_copy(update={"session_status": "failure"})
        first: Final = await read_session_page(
            database, filters=filters, page=1, page_size=2, sort_desc=True, session_cursor=None, cap=100
        )
        assert first.next_cursor is not None
        second: Final = await read_session_page(
            database, filters=filters, page=2, page_size=2, sort_desc=True, session_cursor=first.next_cursor, cap=100
        )
        assert tuple(session.key for session in first.sessions + second.sessions) == ("failed", "mcp", "agent")
        assert not second.has_more
