from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final, TypeVar

import pytest
from e2e_config import MASTER_KEY, PROXY_BASE_URL
from e2e_http import Success, without_retries
from e2e_metadata import step
from mcp_client import McpClient
from mcp_native_read import CleanupError, Connection, InvocationError, ToolRequest, read_native

if TYPE_CHECKING:
    from mcp.types import CallToolResult

T = TypeVar("T")


def required(provider: str, suffix: str) -> str:
    value: Final = os.environ.get(f"E2E_MCP_{provider.upper()}_" + suffix)
    if not value or not value.strip():
        pytest.fail(f"{provider} setup missing {suffix}", pytrace=False)
    return value


@contextmanager
def hosted_connection(client: McpClient, provider: str) -> Generator[Connection, None, None]:
    previous: Final = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        key: Final = required(provider, "KEY")
        alias: Final = required(provider, "ALIAS")
        identity: Final = required(provider, "SERVER_ID")
        if key == MASTER_KEY or not re.fullmatch("[a-z0-9]{1,32}", alias):
            pytest.fail(f"{provider} setup invalid fixture", pytrace=False)
        try:
            with without_retries():
                listing: Final = client.list_servers(key)
        except Exception:
            raise pytest.fail.Exception(f"{provider} setup server list failed", pytrace=False) from None
        if not isinstance(listing, Success):
            pytest.fail(f"{provider} setup server list rejected", pytrace=False)
        matches: Final = [
            (row.server_id, row.alias) for row in listing.data.root if row.alias == alias or row.server_id == identity
        ]
        if matches != [(identity, alias)]:
            pytest.fail(f"{provider} setup server mismatch", pytrace=False)
        yield Connection(PROXY_BASE_URL, alias, key)
    finally:
        logging.disable(previous)


@step("Discover and call the {provider} read tool through /mcp")
def read_hosted(
    provider: str, connection: Connection, request: ToolRequest, decode: Callable[[CallToolResult], T]
) -> T:
    started: Final = time.monotonic()
    try:
        result: Final = asyncio.run(read_native(connection, request))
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
            f"{provider} {stage} failed after {time.monotonic() - started:.2f}s{cleanup}", pytrace=False
        ) from None
    try:
        return decode(result)
    except Exception:
        raise pytest.fail.Exception(f"{provider} response invalid", pytrace=False) from None
