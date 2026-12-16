from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from e2e_metadata import Domain, Route, Subject, meta
from hosted_read import hosted_connection, read_hosted, required
from mcp_client import McpClient
from mcp_native_read import Connection
from notion_read import Notion, parse_notion_page


@pytest.fixture
def notion(client: McpClient) -> Iterator[tuple[Connection, Notion]]:
    try:
        fixture: Final = Notion(
            page_id=required("Notion", "PAGE_ID"),
            marker=required("Notion", "PARAGRAPH_MARKER"),
        )
    except ValueError:
        raise pytest.fail.Exception("Notion setup invalid fixture", pytrace=False) from None
    with hosted_connection(client, "Notion") as connection:
        yield connection, fixture


@pytest.mark.e2e
@pytest.mark.provider_live
@pytest.mark.mcp_hosted
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_notion_native_read(notion: tuple[Connection, Notion]) -> None:
    connection, fixture = notion
    page: Final = read_hosted("Notion", connection, fixture.page_request(), parse_notion_page)
    if page.id != fixture.page_id.replace("-", ""):
        pytest.fail("Notion returned a different page", pytrace=False)
    if page.paragraph != fixture.marker:
        pytest.fail("Notion body paragraph did not match", pytrace=False)
