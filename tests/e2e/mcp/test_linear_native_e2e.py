from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from e2e_metadata import Domain, Route, Subject, meta
from hosted_read import hosted_connection, read_hosted, required
from linear_read import Linear, parse_linear_issue
from mcp_client import McpClient


@pytest.fixture
def linear(client: McpClient) -> Iterator[Linear]:
    issue_id: Final = required("Linear", "ISSUE_ID")
    marker: Final = required("Linear", "DESCRIPTION_MARKER")
    if marker in issue_id:
        pytest.fail("Linear setup invalid fixture", pytrace=False)
    with hosted_connection(client, "Linear") as connection:
        yield Linear(connection, issue_id, marker)


@pytest.mark.e2e
@pytest.mark.provider_live
@pytest.mark.mcp_hosted
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_linear_native_read(linear: Linear) -> None:
    issue: Final = read_hosted("Linear", linear.connection, linear.issue_request(), parse_linear_issue)
    if issue.id != linear.issue_id:
        pytest.fail("Linear returned a different issue", pytrace=False)
    if issue.description != linear.marker:
        pytest.fail("Linear issue description did not match", pytrace=False)
