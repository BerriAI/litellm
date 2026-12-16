"""Capture the flat Rovo catalog on the trusted setup host, then run just the member's pagination check."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from typing import Final

from atlassian_read import RovoCatalog
from mcp_native_read import DiscoveryError, reference_pages

NODE: Final = str(Path(__file__).with_name("test_atlassian_native_e2e.py")) + "::test_atlassian_paginated_read"
ROVO: Final = "https://mcp.atlassian.com/v2/mcp?tools=all"


def main() -> None:
    if os.environ.get("E2E_MCP_HOSTED") != "1" or os.environ.get("E2E_FIXTURE_MODE") != "live":
        raise SystemExit("Atlassian setup requires E2E_MCP_HOSTED=1 and E2E_FIXTURE_MODE=live")
    token: Final = os.environ.pop("ATLASSIAN_QA", "").strip()
    if not token:
        raise SystemExit("Atlassian setup requires ATLASSIAN_QA on the trusted host")
    if token == os.environ.get("E2E_MCP_ATLASSIAN_KEY", "").strip():
        raise SystemExit("Atlassian setup requires a separate LiteLLM member key")
    logging.disable(logging.CRITICAL)
    captured_at: Final = time.monotonic()
    try:
        pages: Final = asyncio.run(reference_pages(ROVO, token))
    except DiscoveryError as exc:
        raise SystemExit(f"Atlassian setup: {exc}") from None
    catalog: Final = RovoCatalog(captured_at=captured_at, pages=pages)
    sys.stderr.write(f"Rovo reference: pages={len(catalog.pages)}, tools={sum(map(len, catalog.pages))}\n")
    try:
        catalog.validated_names()
    except ValueError as exc:
        raise SystemExit(f"Atlassian setup: {exc}") from None
    os.execve(
        sys.executable,
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "--reruns", "0", NODE],
        {
            **os.environ,
            "E2E_MCP_ATLASSIAN_TOOL_PAGES": catalog.model_dump_json(),
            "PYTEST_ADDOPTS": "",
            "PYTHON_DOTENV_DISABLED": "1",
        },
    )


if __name__ == "__main__":
    main()
