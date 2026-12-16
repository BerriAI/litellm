from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Iterator
from typing import Final

import pytest
from e2e_config import MASTER_KEY, PROXY_BASE_URL
from e2e_http import Success, without_retries
from e2e_metadata import Domain, Route, Subject, meta
from linear_read import Linear, parse_linear_issue
from mcp_client import McpClient
from mcp_native_read import CleanupError, Connection, InvocationError, read_native


def _required(suffix: str) -> str:
    value: Final = os.environ.get("E2E_MCP_LINEAR_" + suffix)
    if not value or not value.strip():
        pytest.fail(f"Linear setup missing {suffix}", pytrace=False)
    return value


@pytest.fixture
def linear(client: McpClient) -> Iterator[Linear]:
    previous: Final = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        key: Final = _required("KEY")
        alias: Final = _required("ALIAS")
        identity: Final = _required("SERVER_ID")
        issue_id: Final = _required("ISSUE_ID")
        marker: Final = _required("DESCRIPTION_MARKER")
        if key == MASTER_KEY or not re.fullmatch("[a-z0-9]{1,32}", alias) or marker in issue_id:
            pytest.fail("Linear setup invalid fixture", pytrace=False)
        try:
            with without_retries():
                listing: Final = client.list_servers(key)
        except Exception:
            raise pytest.fail.Exception("Linear setup server list failed", pytrace=False) from None
        if not isinstance(listing, Success):
            pytest.fail("Linear setup server list rejected", pytrace=False)
        matches: Final = [
            (row.server_id, row.alias) for row in listing.data.root if row.alias == alias or row.server_id == identity
        ]
        if matches != [(identity, alias)]:
            pytest.fail("Linear setup server mismatch", pytrace=False)
        yield Linear(Connection(PROXY_BASE_URL, alias, key), issue_id, marker)
    finally:
        logging.disable(previous)


@pytest.mark.e2e
@pytest.mark.provider_live
@pytest.mark.mcp_hosted
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_linear_native_read(linear: Linear) -> None:
    started: Final = time.monotonic()
    try:
        result: Final = asyncio.run(read_native(linear.connection, linear.issue_request()))
    except Exception as exc:
        stage: Final = (
            "cleanup"
            if isinstance(exc, CleanupError)
            else "invocation"
            if isinstance(exc, InvocationError)
            else "discovery"
        )
        cleanup: Final = " (cleanup failed)" if "session cleanup failed" in getattr(exc, "__notes__", ()) else ""
        raise pytest.fail.Exception(
            f"Linear {stage} failed after {time.monotonic() - started:.2f}s{cleanup}", pytrace=False
        ) from None
    try:
        issue: Final = parse_linear_issue(result)
    except Exception:
        raise pytest.fail.Exception("Linear response invalid", pytrace=False) from None
    if issue.id != linear.issue_id:
        pytest.fail("Linear returned a different issue", pytrace=False)
    if issue.description != linear.marker:
        pytest.fail("Linear issue description did not match", pytrace=False)
