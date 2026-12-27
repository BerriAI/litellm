"""Which sessions a logs page shows and how many match, read from the newest rows instead of every row. Reads grow
until one settles both, so the result is what grouping every row would give."""

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final, TypeAlias

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.proxy.utils import read_spend_rows
from litellm.repositories import rows as database_rows
from litellm.repositories.spend_log_filters import SpendLogFilters


class _ReadRow(TypedDict):
    session_key: ReadOnly[str | None]
    api_key: ReadOnly[str | None]
    last_activity: ReadOnly[str | None]
    settled: ReadOnly[bool | None]
    rows_read: ReadOnly[int]
    session_count: ReadOnly[int]


_PAGE_ROWS: Final = TypeAdapter(tuple[_ReadRow, ...])


@dataclass(frozen=True, slots=True)
class Session:
    key: str
    api_key: str
    last_activity: str


@dataclass(frozen=True, slots=True)
class SessionPage:
    sessions: tuple[Session, ...]
    has_more: bool
    next_cursor: str | None
    total: int
    total_is_capped: bool


@dataclass(frozen=True, slots=True)
class _Request:
    cursor: tuple[str, str, str] | None
    offset: int
    page_limit: int
    sort_desc: bool
    status: str | None
    cap: int

    def first_read_size(self) -> int | None:
        """Every row when oldest first, or when filtered by outcome, which any of a session's rows can decide. Otherwise
        the fewest that could settle a page: a session past the cap and an older row."""
        return self.cap + 2 if self.sort_desc and self.status is None else None


@dataclass(frozen=True, slots=True)
class _Read:
    candidates: tuple[Session, ...]
    last_settled: bool
    rows_read: int
    session_count: int
    saw_every_row: bool

    def settles(self, request: _Request) -> bool:
        page_settled: Final = (
            request.page_limit <= 0
            or self.saw_every_row
            or (len(self.candidates) > request.page_limit and self.last_settled)
        )
        return page_settled and (self.saw_every_row or self.session_count > request.cap)

    def next_size(self, request: _Request) -> int:
        rows_per_session: Final = self.rows_read / self.session_count
        return max(2 * self.rows_read, math.ceil(1.25 * (request.cap + 1) * rows_per_session))


_Reader: TypeAlias = Callable[[int | None], Awaitable[_Read]]


def _parse_session_cursor(session_cursor: str | None) -> tuple[str, str, str] | None:
    if session_cursor is None or session_cursor.count("|") < 2:
        return None
    last_activity, _, rest = session_cursor.partition("|")
    api_key, _, session_key = rest.partition("|")
    if not last_activity or not session_key:
        return None
    return (last_activity, session_key, api_key)


async def read_session_page(
    prisma_client: object,
    *,
    filters: SpendLogFilters,
    page: int,
    page_size: int,
    sort_desc: bool,
    session_cursor: str | None,
    cap: int,
) -> SessionPage:
    cursor: Final = _parse_session_cursor(session_cursor)
    offset: Final = (page - 1) * page_size if cursor is None else 0
    request: Final = _Request(cursor, offset, min(page_size, cap - offset), sort_desc, filters.session_status, cap)
    take: Final = request.page_limit + 1 if request.page_limit > 0 else 0
    last_activity, session_key, api_key = cursor or (None, None, None)

    async def read(size: int | None) -> _Read:
        values: Final = await read_spend_rows(
            prisma_client,
            lambda tx: database_rows.SpendLogRowsRepository(tx).scan_log_sessions(
                filters,
                size,
                last_activity,
                session_key,
                api_key,
                sort_desc,
                take,
                offset if take else 0,
            ),
        )
        rows: Final = _PAGE_ROWS.validate_python(values)
        rows_read: Final = rows[0]["rows_read"]
        return _Read(
            candidates=tuple(
                Session(str(row["session_key"]), str(row["api_key"]), str(row["last_activity"]))
                for row in rows
                if row["session_key"] is not None
            ),
            last_settled=bool(rows[-1]["settled"]),
            rows_read=rows_read,
            session_count=rows[0]["session_count"],
            saw_every_row=size is None or rows_read < size,
        )

    return await _session_page(read, request)


async def _session_page(read: _Reader, request: _Request) -> SessionPage:
    last = await read(request.first_read_size())  # rebind-ok: each read replaces the last until one settles the page
    while not last.settles(request):
        last = await read(last.next_size(request))
    has_more: Final = len(last.candidates) > request.page_limit
    sessions: Final = last.candidates[: request.page_limit]
    final: Final = sessions[-1] if has_more and sessions else None
    return SessionPage(
        sessions=sessions,
        has_more=has_more,
        next_cursor=f"{final.last_activity}|{final.api_key}|{final.key}" if final else None,
        total=min(last.session_count, request.cap),
        total_is_capped=last.session_count > request.cap,
    )
