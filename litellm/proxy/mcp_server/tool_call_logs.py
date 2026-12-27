"""Everyone's MCP tool calls, for someone who watches MCP. Arguments and results are never read from the database."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated, Final, Literal, Protocol, TypeAlias

from fastapi import HTTPException, status
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

from litellm.proxy.mcp_server.role_view import is_address, upstream_reason
from litellm.repositories import rows as database_rows

_LONGEST_RANGE: Final = timedelta(days=31)
# the database refuses a NUL byte with an error of its own
_Text: TypeAlias = Annotated[str, Field(pattern=r"^[^\x00]*$")]


class ToolCallFilters(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_date: AwareDatetime
    end_date: AwareDatetime
    user_id: _Text | None = None
    team_id: _Text | None = None
    server: Annotated[_Text | None, Field(description="A server's name or id")] = None
    tool: _Text | None = None
    status: Literal["success", "failure"] | None = None
    page_size: Annotated[int, Field(ge=1, le=100)] = 50
    cursor: Annotated[str | None, Field(description="next_cursor of the previous page")] = None


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    started_at: datetime
    ended_at: datetime
    user_id: str | None
    team_id: str | None
    status: str
    tool: str | None
    server_name: str | None
    server_id: str | None
    error_code: str | None
    error_message: Annotated[str | None, Field(description="Why the call failed, in the gateway's words")]


class ToolCallPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    calls: tuple[ToolCall, ...]
    next_cursor: str | None


class ReadRows(Protocol):
    async def __call__(self, query: "ToolCallQuery", /) -> Sequence[Mapping[str, object]]: ...


_ROWS: Final = TypeAdapter(tuple[ToolCall, ...])
_TIME: Final[TypeAdapter[datetime]] = TypeAdapter(AwareDatetime)


@dataclass(frozen=True, slots=True)
class _Position:
    started_at: str | None = None
    request_id: str | None = None


@dataclass(frozen=True, slots=True)
class ServerSpellings:
    """The other ways a call names the server a filter asks for: a refused one stores a name and no id."""

    server_id: str | None = None
    name: str | None = None
    server_name: str | None = None


@dataclass(frozen=True, slots=True)
class ToolCallQuery:
    start: str
    end: str
    filters: ToolCallFilters
    position: _Position
    server: ServerSpellings


async def fetch_tool_call_page(prisma_client: object, query: ToolCallQuery) -> Sequence[Mapping[str, object]]:
    from litellm.proxy.utils import read_spend_rows

    filters: Final = query.filters
    return await read_spend_rows(
        prisma_client,
        lambda transaction: database_rows.SpendLogRowsRepository(transaction).tool_call_page(
            query.start,
            query.end,
            filters.user_id,
            filters.team_id,
            filters.server,
            filters.tool,
            filters.status,
            query.position.started_at,
            query.position.request_id,
            filters.page_size + 1,
            query.server.server_id,
            query.server.name,
            query.server.server_name,
        ),
        what="Reading tool calls",
    )


_AS_ASKED: Final = ServerSpellings()


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": message})


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _sent(moment: datetime) -> str:
    """The database refuses an offset past 15:59, so it is only ever sent UTC."""
    try:
        return _utc(moment).isoformat()
    except OverflowError as exc:
        raise _bad_request("Dates must still be between the years 1 and 9999 in UTC.") from exc


def _position(cursor: str | None) -> _Position:
    if not cursor:
        return _Position()
    started_at, separator, request_id = cursor.partition("|")
    try:
        moment: Final = _TIME.validate_python(started_at)
    except ValueError as exc:
        raise _bad_request("cursor must be a next_cursor this route returned.") from exc
    if not separator or not request_id or "\x00" in request_id:
        raise _bad_request("cursor must be a next_cursor this route returned.")
    return _Position(_sent(moment), request_id)


def _in_our_words(call: ToolCall, addresses: Sequence[str | None]) -> ToolCall:
    """An upstream's own error text can quote a credential, and so can an address saved as a server's name.

    A server that is since gone leaves no address to compare with, so any name holding a "/" is left out.
    """
    stored: Final = call.server_name
    name: Final = None if stored and ("/" in stored or is_address(stored, addresses)) else stored
    return call.model_copy(update={"server_name": name, "error_message": upstream_reason(call.error_message)})


async def read_tool_calls(
    filters: ToolCallFilters,
    read_rows: ReadRows,
    server: ServerSpellings = _AS_ASKED,
    addresses: Sequence[str | None] = (),
) -> ToolCallPage:
    """One page of calls, newest first. ``next_cursor`` is set when older calls remain in the range.

    ``server`` is the server ``filters.server`` names, by its id or by a name.
    ``addresses`` are the known servers' URLs, none of which is returned as a server's name.
    """
    if not timedelta(0) <= filters.end_date - filters.start_date <= _LONGEST_RANGE:
        raise _bad_request(f"end_date must be at most {_LONGEST_RANGE.days} days after start_date.")
    position: Final = _position(filters.cursor)
    rows: Final = _ROWS.validate_python(
        await read_rows(ToolCallQuery(_sent(filters.start_date), _sent(filters.end_date), filters, position, server))
    )
    page: Final = rows[: filters.page_size]
    return ToolCallPage(
        calls=tuple(_in_our_words(call, addresses) for call in page),
        next_cursor=f"{_utc(page[-1].started_at).isoformat()}|{page[-1].request_id}" if len(rows) > len(page) else None,
    )
