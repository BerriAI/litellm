from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest

from litellm.proxy.mcp_server.tool_call_logs import ToolCallFilters, read_tool_calls
from litellm.types.mcp_server.mcp_server_manager import MCPServer

STARTED: Final = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
SAVED: Final = STARTED - timedelta(hours=1)
ROW: Final = {
    "request_id": "call",
    "started_at": STARTED,
    "ended_at": STARTED + timedelta(seconds=10),
    "call_type": "call_mcp_tool",
    "user_id": None,
    "team_id": None,
    "status": "failure",
    "tool": "add",
    "server_name": "srv",
    "server_id": "server",
    "error_code": None,
    "error_message": "key zq-before was refused",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version, shown",
    [(SAVED.isoformat(), "key zq-before was refused"), (None, None), ((SAVED - timedelta(days=1)).isoformat(), None)],
    ids=["the current credential", "a credential of the caller's", "an earlier credential"],
)
async def test_an_error_is_shown_only_when_no_unknown_credential_can_be_in_it(
    version: str | None, shown: str | None
) -> None:
    server: Final = MCPServer(
        server_id="server",
        name="srv",
        transport="http",
        url="https://mcp.example.com",
        auth_type="bearer_token",
        authentication_token="zq-after",
        updated_at=SAVED,
    )

    async def rows(_: str, /, *__: object) -> Sequence[Mapping[str, object]]:
        return ({**ROW, "credential_version": version},)

    asked: Final = ToolCallFilters(start_date=STARTED, end_date=STARTED + timedelta(hours=1))
    (call,) = (await read_tool_calls(asked, rows, lambda _: server)).calls
    assert (call.error_message, call.error_hidden) == (shown, shown is None)
