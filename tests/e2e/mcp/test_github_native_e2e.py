from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from e2e_metadata import Domain, Route, Subject, meta
from github_read import GitHub, parse_github_file
from hosted_read import hosted_connection, read_hosted, required
from mcp_client import McpClient
from mcp_native_read import Connection


@pytest.fixture
def github(client: McpClient) -> Iterator[tuple[Connection, GitHub]]:
    try:
        fixture: Final = GitHub(
            owner=required("GitHub", "OWNER"),
            repo=required("GitHub", "REPO"),
            path=required("GitHub", "PATH"),
            commit=required("GitHub", "COMMIT"),
            sha256=required("GitHub", "SHA256"),
        )
    except ValueError:
        raise pytest.fail.Exception("GitHub setup invalid fixture", pytrace=False) from None
    with hosted_connection(client, "GitHub") as connection:
        yield connection, fixture


@pytest.mark.e2e
@pytest.mark.provider_live
@pytest.mark.mcp_hosted
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_github_native_read(github: tuple[Connection, GitHub]) -> None:
    connection, fixture = github
    file: Final = read_hosted("GitHub", connection, fixture.file_request(), parse_github_file)
    if file.uri != fixture.uri:
        pytest.fail("GitHub returned a different file or commit", pytrace=False)
    if file.sha256 != fixture.sha256:
        pytest.fail("GitHub file digest did not match", pytrace=False)
