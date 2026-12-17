from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Final

import pytest
from atlassian_read import Atlassian, parse_atlassian_issue
from e2e_config import settle_propagation
from e2e_metadata import Domain, Route, Subject, meta
from hosted_read import hosted_connection, read_hosted, required
from mcp_client import McpClient
from mcp_native_read import Connection, ToolRequest


@pytest.fixture
def atlassian(client: McpClient) -> Iterator[tuple[Connection, Atlassian]]:
    scheduled: Final = os.environ.get("E2E_ATLASSIAN_V1") == "1"
    try:
        fixture: Final = Atlassian(
            cloud_id=required("Atlassian", "CLOUD_ID"),
            issue_key=required("Atlassian", "ISSUE_KEY"),
            marker=required("Atlassian", "SUMMARY_MARKER"),
            issue_id=required("Atlassian", "ISSUE_ID") if scheduled else None,
        )
        if scheduled:
            settle_propagation(float(required("Atlassian", "WRITTEN_AT")))
    except ValueError:
        raise pytest.fail.Exception("Atlassian setup invalid fixture", pytrace=False) from None
    with hosted_connection(client, "Atlassian") as connection:
        yield connection, fixture


@pytest.mark.e2e
@pytest.mark.provider_live
@pytest.mark.mcp_hosted("atlassian_read")
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_atlassian_native_read(atlassian: tuple[Connection, Atlassian]) -> None:
    connection, fixture = atlassian
    _verify_issue(connection, fixture, fixture.issue_request())


@pytest.mark.e2e
@pytest.mark.provider_live
@pytest.mark.mcp_hosted
@pytest.mark.mcp_atlassian_pagination
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_atlassian_paginated_read(atlassian: tuple[Connection, Atlassian]) -> None:
    connection, fixture = atlassian
    try:
        request: Final = fixture.paginated_issue_request(connection.alias, required("Atlassian", "TOOL_PAGES"))
    except ValueError:
        raise pytest.fail.Exception(
            "Atlassian setup requires a fresh, complete catalog from run_atlassian_pagination.py", pytrace=False
        ) from None
    _verify_issue(connection, fixture, request)


def _verify_issue(connection: Connection, fixture: Atlassian, request: ToolRequest) -> None:
    issue: Final = read_hosted("Atlassian", connection, request, parse_atlassian_issue)
    if issue.key != fixture.issue_key or (fixture.issue_id is not None and issue.issue_id != fixture.issue_id):
        pytest.fail("Atlassian returned a different issue", pytrace=False)
    if issue.summary != fixture.marker:
        pytest.fail("Atlassian issue summary did not match", pytrace=False)
    if not issue.is_from(fixture.cloud_id):
        pytest.fail("Atlassian returned an issue from a different cloud site", pytrace=False)
