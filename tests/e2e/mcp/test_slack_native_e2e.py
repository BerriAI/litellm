from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from e2e_metadata import Domain, Route, Subject, meta
from hosted_read import hosted_connection, read_hosted, required
from mcp_client import McpClient
from mcp_native_read import Connection
from slack_read import Slack, parse_slack_thread


@pytest.fixture
def slack(client: McpClient) -> Iterator[tuple[Connection, Slack]]:
    try:
        fixture: Final = Slack(
            channel_id=required("Slack", "CHANNEL_ID"),
            thread_ts=required("Slack", "THREAD_TS"),
            reply_ts=required("Slack", "REPLY_TS"),
            marker=required("Slack", "REPLY_MARKER"),
        )
    except ValueError:
        raise pytest.fail.Exception("Slack setup invalid fixture", pytrace=False) from None
    with hosted_connection(client, "Slack") as connection:
        yield connection, fixture


@pytest.mark.e2e
@pytest.mark.provider_live
@pytest.mark.mcp_hosted
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_slack_native_read(slack: tuple[Connection, Slack]) -> None:
    connection, fixture = slack
    thread: Final = read_hosted("Slack", connection, fixture.thread_request(), parse_slack_thread)
    if thread.thread_ts != fixture.thread_ts:
        pytest.fail("Slack returned a different thread", pytrace=False)
    if thread.reply_text(fixture.reply_ts) != fixture.marker:
        pytest.fail("Slack thread reply did not match", pytrace=False)
