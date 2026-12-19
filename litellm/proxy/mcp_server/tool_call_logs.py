"""Everyone's MCP calls for someone who watches MCP. Arguments and results are never read from the database."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated, Final, Literal, Protocol

from fastapi import HTTPException, status
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

from litellm.proxy.mcp_server.role_view import hide_upstream_details, shared_credential_version
from litellm.proxy.spend_tracking.session_page import MCP_CALL_TYPES_SQL
from litellm.types.mcp_server.mcp_server_manager import MCPServer

_LONGEST_RANGE: Final = timedelta(days=31)
_CALL: Final = "metadata->'mcp_tool_call_metadata'"
_ERROR: Final = "metadata->'error_information'"
_UTC: Final = "::timestamptz AT TIME ZONE 'UTC'"
# Unused filters are null, so the statement never changes shape.
# bounded-ok: MCP_CALL_TYPES_SQL, two names
_PAGE: Final = f"""
SELECT request_id, "startTime" AS started_at, "endTime" AS ended_at, call_type, "user" AS user_id, team_id,
       COALESCE(status, 'success') AS status,
       {_CALL}->>'name' AS tool, {_CALL}->>'mcp_server_name' AS server_name, {_CALL}->>'mcp_server_id' AS server_id,
       {_ERROR}->>'error_code' AS error_code, {_ERROR}->>'error_message' AS error_message,
       {_CALL}->>'mcp_shared_credential_version' AS credential_version
FROM "LiteLLM_SpendLogs"
WHERE call_type IN {MCP_CALL_TYPES_SQL}
  AND "startTime" >= ($1{_UTC}) AND "startTime" <= ($2{_UTC})
  AND ($3::text IS NULL OR "user" = $3::text)
  AND ($4::text IS NULL OR team_id = $4::text)
  AND ($5::text IS NULL OR $5::text IN ({_CALL}->>'mcp_server_id', {_CALL}->>'mcp_server_name'))
  AND ($6::text IS NULL OR {_CALL}->>'name' = $6::text)
  AND ($7::text IS NULL OR COALESCE(status, 'success') = $7::text)
  AND ($8::text IS NULL OR ("startTime", request_id) < ($8{_UTC}, $9::text))
ORDER BY "startTime" DESC, request_id DESC
LIMIT $10::int
"""


class ToolCallFilters(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_date: AwareDatetime
    end_date: AwareDatetime
    user_id: str | None = None
    team_id: str | None = None
    server: Annotated[str | None, Field(description="A server's name or id")] = None
    tool: str | None = None
    status: Literal["success", "failure"] | None = None
    page_size: Annotated[int, Field(ge=1, le=100)] = 50
    cursor: Annotated[str | None, Field(description="next_cursor of the previous page")] = None


class _Call(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    started_at: datetime
    ended_at: datetime
    call_type: str
    user_id: str | None
    team_id: str | None
    status: str
    tool: str | None
    server_name: str | None
    server_id: str | None
    error_code: str | None
    error_message: str | None


class _StoredCall(_Call):
    credential_version: str | None


class ToolCall(_Call):
    """One MCP call as a role shows it."""

    error_hidden: Annotated[bool, Field(description="The call has an error text that a role may not see")]


class ToolCallPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    calls: tuple[ToolCall, ...]
    next_cursor: str | None


class ReadRows(Protocol):
    async def __call__(self, query: str, /, *args: object) -> Sequence[Mapping[str, object]]: ...


class FindServer(Protocol):
    def __call__(self, server_id: str) -> MCPServer | None: ...


_ROWS: Final = TypeAdapter(tuple[_StoredCall, ...])
_TIME: Final[TypeAdapter[datetime]] = TypeAdapter(AwareDatetime)


@dataclass(frozen=True, slots=True)
class _Position:
    started_at: str | None = None
    request_id: str | None = None


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": message})


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _position(cursor: str | None) -> _Position:
    if not cursor:
        return _Position()
    started_at, separator, request_id = cursor.partition("|")
    try:
        moment: Final = _TIME.validate_python(started_at)
    except ValueError as exc:
        raise _bad_request("cursor must be a next_cursor this route returned.") from exc
    if not separator or not request_id:
        raise _bad_request("cursor must be a next_cursor this route returned.")
    return _Position(moment.isoformat(), request_id)


def _error_shown(call: _StoredCall, find_server: FindServer) -> str | None:
    """Only a server's current secrets can be cleaned out, so text shows only for a call that sent no others."""
    running: Final = find_server(call.server_id) if call.server_id else None
    if running is None or not call.credential_version:
        return None
    if call.credential_version != shared_credential_version(running):
        return None
    return hide_upstream_details(call.error_message, running)


def _as_shown(call: _StoredCall, error: str | None) -> ToolCall:
    return ToolCall.model_validate(
        {**call.model_dump(), "error_message": error, "error_hidden": error is None and bool(call.error_message)}
    )


async def read_tool_calls(filters: ToolCallFilters, read_rows: ReadRows, find_server: FindServer) -> ToolCallPage:
    if not timedelta(0) <= filters.end_date - filters.start_date <= _LONGEST_RANGE:
        raise _bad_request(f"end_date must be at most {_LONGEST_RANGE.days} days after start_date.")
    position: Final = _position(filters.cursor)
    rows: Final = _ROWS.validate_python(
        await read_rows(
            _PAGE,
            filters.start_date.isoformat(),
            filters.end_date.isoformat(),
            filters.user_id,
            filters.team_id,
            filters.server,
            filters.tool,
            filters.status,
            position.started_at,
            position.request_id,
            filters.page_size + 1,
        )
    )
    page: Final = rows[: filters.page_size]
    return ToolCallPage(
        calls=tuple(_as_shown(call, _error_shown(call, find_server)) for call in page),
        next_cursor=f"{_utc(page[-1].started_at).isoformat()}|{page[-1].request_id}" if len(rows) > len(page) else None,
    )
