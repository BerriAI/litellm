import itertools
import random
from collections.abc import Sequence
from typing import Final, TypeAlias

import pytest

from litellm.proxy.spend_tracking.session_page import (
    Session,
    _parse_session_cursor,
    _Read,
    _Request,
    _session_page,
)

_Row: TypeAlias = tuple[int, str, str]  # (startTime, session key, api_key)
_Ranked: TypeAlias = tuple[int, str, str]  # (last activity, session key, api_key)


def _session_of(row: _Row) -> tuple[str, str]:
    return row[1], row[2]


def _ranked(rows: Sequence[_Row], request: _Request) -> tuple[_Ranked, ...]:
    """The sessions in ``rows`` in page order, after the request's cursor or offset."""
    by_session: Final = itertools.groupby(sorted(rows, key=_session_of), key=_session_of)
    ranked: Final = tuple(
        sorted(
            ((max(start for start, _, _ in group), key, api_key) for (key, api_key), group in by_session),
            reverse=request.sort_desc,
        )
    )
    if request.cursor is None:
        return ranked[request.offset :]
    cursor: Final = (int(request.cursor[0]), request.cursor[1], request.cursor[2])
    return tuple(session for session in ranked if (session < cursor if request.sort_desc else session > cursor))


class _Reads:
    """Reads like the page query, whose LIMIT cuts tied rows lowest key first, the opposite of page order. It fails a
    read no larger than the one before, since only growing reads end the loop."""

    def __init__(self, rows: Sequence[_Row], request: _Request, every_row: bool = False) -> None:
        self.newest_first: Final = tuple(sorted(rows, key=lambda row: (-row[0], row[1], row[2])))
        self.request: Final = request
        self.every_row: Final = every_row
        self.budgets: tuple[int | None, ...] = ()

    async def __call__(self, budget: int | None) -> _Read:
        assert not self.budgets or (self.budgets[-1] is not None and (budget is None or budget > self.budgets[-1])), (
            self.budgets,
            budget,
        )
        self.budgets = (*self.budgets, budget)
        taken: Final = self.newest_first if budget is None or self.every_row else self.newest_first[:budget]
        page: Final = _ranked(taken, self.request)[: self.request.page_limit + 1] if self.request.page_limit > 0 else ()
        return _Read(
            candidates=tuple(Session(key, api_key, f"{at:06d}") for at, key, api_key in page),
            last_settled=bool(page) and page[-1][0] > taken[-1][0],
            rows_read=len(taken),
            session_count=len(frozenset(_session_of(row) for row in taken)),
            saw_every_row=budget is None or self.every_row or len(taken) < budget,
        )


def _session_rows(rng: random.Random, index: int, clock: int) -> tuple[_Row, ...]:
    start, length = rng.randrange(0, clock), rng.choice((1, 1, 2, 3, 8, 40))
    return tuple((start + rng.randrange(0, 30), f"s{index:03d}", rng.choice(("k1", "k2"))) for _ in range(length))


def _sessions(rng: random.Random) -> tuple[_Row, ...]:
    """Sessions of one to forty rows over a short clock, so many rows share a time."""
    clock: Final = rng.choice((3, 40, 400))
    return tuple(
        itertools.chain.from_iterable(_session_rows(rng, index, clock) for index in range(rng.randrange(1, 120)))
    )


def _random_cursor(rng: random.Random, ranked: Sequence[_Ranked]) -> tuple[str, str, str]:
    at, key, api_key = ranked[rng.randrange(len(ranked))]
    return f"{at:06d}", key, api_key


def _request(rng: random.Random, rows: Sequence[_Row]) -> _Request:
    cap, page_size, sort_desc = rng.randrange(2, 60), rng.randrange(1, 12), rng.random() < 0.8
    mode: Final = rng.choice(("first", "offset", "cursor"))
    full: Final = _ranked(rows, _Request(None, 0, 0, sort_desc, None, cap))
    cursor: Final = _random_cursor(rng, full) if mode == "cursor" and full else None
    offset: Final = (rng.randrange(1, 2 * cap // page_size + 3) - 1) * page_size if mode == "offset" else 0
    return _Request(cursor, offset, min(page_size, cap - offset), sort_desc, None, cap)


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.asyncio
async def test_a_page_read_from_the_newest_rows_matches_grouping_every_row(seed: int) -> None:
    rng: Final = random.Random(seed)
    rows: Final = _sessions(rng)
    for request in tuple(_request(rng, rows) for _ in range(12)):
        grouped = await _session_page(_Reads(rows, request, every_row=True), request)
        assert await _session_page(_Reads(rows, request), request) == grouped, request


@pytest.mark.parametrize(
    "rows_per_session, expected_budgets",
    [
        pytest.param(1, (102,), id="one-read-holds-the-cap"),
        pytest.param(2, (102, 253), id="sized-by-the-first-reads-density"),
        pytest.param(50, (102, 4293, 8586), id="doubles-when-the-density-misleads"),
        pytest.param(500, (102, 12878, 62533), id="re-sized-by-each-reads-density"),
    ],
)
@pytest.mark.asyncio
async def test_reads_grow_by_the_last_reads_rows_per_session_until_one_settles_the_page(
    rows_per_session: int, expected_budgets: tuple[int, ...]
) -> None:
    """150 sessions a row per second apart. A cap of 100 starts at 100 + 2 rows."""
    rows: Final = tuple((index, f"s{index // rows_per_session:05d}", "k") for index in range(150 * rows_per_session))
    request: Final = _Request(cursor=None, offset=0, page_limit=10, sort_desc=True, status=None, cap=100)
    reads: Final = _Reads(rows, request)
    await _session_page(reads, request)
    assert reads.budgets == expected_budgets


@pytest.mark.asyncio
async def test_a_session_tied_with_the_reads_oldest_row_is_not_trusted() -> None:
    """Thirty one-row sessions share one time and the first read takes 12 of them. The page's sixth session sits at the
    read's oldest time, where the LIMIT may have cut a session that ranks before it, so the page reads on."""
    rows: Final = tuple((0, f"s{index:02d}", "k") for index in range(30))
    request: Final = _Request(cursor=None, offset=0, page_limit=5, sort_desc=True, status=None, cap=10)
    reads: Final = _Reads(rows, request)
    page: Final = await _session_page(reads, request)
    assert tuple(session.key for session in page.sessions) == ("s29", "s28", "s27", "s26", "s25")
    assert reads.budgets == (12, 24, 48)


@pytest.mark.parametrize("session_count, expected_total", [(100, (100, False)), (101, (100, True))])
@pytest.mark.asyncio
async def test_the_total_is_capped_only_past_the_cap(session_count: int, expected_total: tuple[int, bool]) -> None:
    rows: Final = tuple((index, f"s{index:05d}", "k") for index in range(session_count))
    request: Final = _Request(cursor=None, offset=0, page_limit=10, sort_desc=True, status=None, cap=100)
    page: Final = await _session_page(_Reads(rows, request), request)
    assert (page.total, page.total_is_capped) == expected_total


@pytest.mark.asyncio
async def test_a_page_number_near_the_bigint_limit_reads_once() -> None:
    rows: Final = tuple((index, f"s{index:05d}", "k") for index in range(500))
    offset: Final = (9_300_000_000_000_000 - 1) * 1000
    request: Final = _Request(
        cursor=None, offset=offset, page_limit=min(1000, 100 - offset), sort_desc=True, status=None, cap=100
    )
    reads: Final = _Reads(rows, request)
    page: Final = await _session_page(reads, request)
    assert reads.budgets == (102,)
    assert (page.sessions, page.total, page.total_is_capped) == ((), 100, True)


@pytest.mark.parametrize(
    "sort_desc, status",
    [pytest.param(False, None, id="oldest-first"), pytest.param(True, "failure", id="filtered-by-outcome")],
)
@pytest.mark.asyncio
async def test_a_page_that_needs_every_row_reads_them_once(sort_desc: bool, status: str | None) -> None:
    rows: Final = tuple((index, f"s{index:05d}", "k") for index in range(500))
    request: Final = _Request(cursor=None, offset=0, page_limit=10, sort_desc=sort_desc, status=status, cap=100)
    reads: Final = _Reads(rows, request)
    await _session_page(reads, request)
    assert reads.budgets == (None,)


def test_parse_session_cursor() -> None:
    assert _parse_session_cursor(None) is None
    assert _parse_session_cursor("no-delimiter") is None
    assert _parse_session_cursor("2026-08-29 10:00:00|sess-1") is None
    assert _parse_session_cursor("|hashed-key|sess-1") is None
    assert _parse_session_cursor("2026-08-29 10:00:00|hashed-key|") is None
    assert _parse_session_cursor("2026-08-29 10:00:00|hashed-key|sess-1") == (
        "2026-08-29 10:00:00",
        "sess-1",
        "hashed-key",
    )
    assert _parse_session_cursor("2026-08-29 10:00:00.123|hashed-key|sess|with|pipes") == (
        "2026-08-29 10:00:00.123",
        "sess|with|pipes",
        "hashed-key",
    )


@pytest.mark.asyncio
async def test_a_read_that_fills_its_size_is_not_taken_for_every_row() -> None:
    request: Final = _Request(None, 0, 10, True, None, 100)
    reads: Final = _Reads(tuple((index, str(index % 50), "same") for index in range(9000)), request)
    page: Final = await _session_page(reads, request)
    assert reads.budgets == (102, 258, 652, 1647, 4159, 10502)
    assert (page.total, page.total_is_capped) == (50, False)


@pytest.mark.parametrize("page_number", [pytest.param(5, id="at-the-cap"), pytest.param(6, id="past-the-cap")])
@pytest.mark.asyncio
async def test_a_page_starting_at_or_past_the_cap_reads_once_and_shows_no_session(page_number: int) -> None:
    request: Final = _Request(None, (page_number - 1) * 25, 0, True, None, 100)
    reads: Final = _Reads(tuple((index, str(index), "same") for index in range(150)), request)
    page: Final = await _session_page(reads, request)
    assert len(reads.budgets) == 1
    assert (page.sessions, page.total, page.total_is_capped) == ((), 100, True)
