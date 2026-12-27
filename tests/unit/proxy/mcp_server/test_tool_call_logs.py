from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.proxy.mcp_server.tool_call_logs import ToolCallFilters, ToolCallQuery, read_tool_calls

STARTED: Final = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
ASKED: Final = ToolCallFilters(start_date=STARTED, end_date=STARTED + timedelta(hours=1), page_size=2)
GENERIC: Final = "Something went wrong with this server. A proxy admin can see the details."


def _row(request_id: str, error_message: str | None = None) -> Mapping[str, object]:
    return {
        "request_id": request_id,
        "started_at": STARTED.replace(tzinfo=None),
        "ended_at": STARTED.replace(tzinfo=None),
        "user_id": "ann",
        "team_id": None,
        "status": "failure" if error_message else "success",
        "tool": "add",
        "server_name": "srv",
        "server_id": "server",
        "error_code": None,
        "error_message": error_message,
    }


def _rows_of(*rows: Mapping[str, object]):
    async def read(_: ToolCallQuery, /) -> Sequence[Mapping[str, object]]:
        return rows

    return read


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, shown",
    [
        (None, None),
        ("upstream returned HTTP 401: key zqsecret was refused", "The server answered with HTTP status 401."),
        ("key zqsecret was refused", GENERIC),
    ],
    ids=["success", "a status", "any other text"],
)
async def test_nobody_reads_an_upstreams_own_error_text(stored: str | None, shown: str | None) -> None:
    (call,) = (await read_tool_calls(ASKED, _rows_of(_row("one", stored)))).calls
    assert call.error_message == shown
    assert "zqsecret" not in call.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved, shown",
    [
        ("https://mcp.example.com/v1?key=zqsecret", None),
        ("127.0.0.1:29611/mcp/zqsecret", None),
        ("zqsecret@mcp.example.com", None),
        ("gone.example.com/v1/zqsecret", None),
        ("weather server.v2-eu", "weather server.v2-eu"),
    ],
    ids=["a URL", "no scheme", "a known server's address", "the address of a server since gone", "a name"],
)
async def test_a_servers_name_is_returned_only_when_it_is_not_an_address(saved: str, shown: str | None) -> None:
    stored: Final = {**_row("one"), "server_name": saved}
    known: Final = ("https://zqsecret@mcp.example.com/", None)
    (call,) = (await read_tool_calls(ASKED, _rows_of(stored), addresses=known)).calls
    assert (call.server_name, call.server_id) == (shown, "server")
    assert shown is not None or "zqsecret" not in call.model_dump_json()


@pytest.mark.asyncio
async def test_the_database_is_sent_utc_whatever_offset_was_asked_for() -> None:
    far: Final = timezone(timedelta(hours=23))
    asked: Final = ASKED.model_copy(
        update={
            "start_date": STARTED.astimezone(far),
            "end_date": STARTED.astimezone(far),
            "cursor": f"{STARTED.astimezone(far).isoformat()}|a",
        }
    )
    sent: Final[list[object]] = []

    async def read(query: ToolCallQuery, /) -> Sequence[Mapping[str, object]]:
        sent.extend((query.start, query.end, query.position.started_at))
        return ()

    await read_tool_calls(asked, read)
    assert sent == [STARTED.isoformat()] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "moment",
    ["0001-01-01T00:00:00+23:00", "9999-12-31T23:00:00-23:00"],
    ids=["before year 1", "after year 9999"],
)
async def test_a_date_with_no_utc_form_is_refused_before_the_database(moment: str) -> None:
    async def never(_: ToolCallQuery, /) -> Sequence[Mapping[str, object]]:
        raise AssertionError("the database was read")

    asked: Final = ToolCallFilters.model_validate({"start_date": moment, "end_date": moment})
    with pytest.raises(HTTPException) as refused:
        await read_tool_calls(asked, never)
    assert refused.value.status_code == 400


@pytest.mark.parametrize("field", ["user_id", "team_id", "server", "tool"])
def test_a_filter_with_a_null_byte_is_refused(field: str) -> None:
    with pytest.raises(ValidationError):
        ToolCallFilters.model_validate({**ASKED.model_dump(), field: "a\x00b"})


@pytest.mark.asyncio
async def test_a_cursor_is_given_only_while_older_calls_remain() -> None:
    full: Final = await read_tool_calls(ASKED, _rows_of(_row("c"), _row("b"), _row("a")))
    assert [call.request_id for call in full.calls] == ["c", "b"]
    assert full.next_cursor == "2026-03-01T12:00:00+00:00|b"
    last: Final = await read_tool_calls(ASKED, _rows_of(_row("b"), _row("a")))
    assert last.next_cursor is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "asked",
    [
        {"end_date": STARTED + timedelta(days=32)},
        {"end_date": STARTED - timedelta(seconds=1)},
        {"cursor": "nonsense"},
        {"cursor": "nonsense|call"},
        {"cursor": "2026-03-01T12:00:00+00:00|"},
        {"cursor": "2026-03-01T12:00:00+00:00|a\x00b"},
    ],
    ids=["32 days", "backwards", "no separator", "no time", "no call", "a null byte"],
)
async def test_a_range_or_cursor_that_makes_no_sense_is_refused_before_the_database(
    asked: Mapping[str, object],
) -> None:
    async def never(_: ToolCallQuery, /) -> Sequence[Mapping[str, object]]:
        raise AssertionError("the database was read")

    with pytest.raises(HTTPException) as refused:
        await read_tool_calls(ASKED.model_copy(update=dict(asked)), never)
    assert refused.value.status_code == 400
