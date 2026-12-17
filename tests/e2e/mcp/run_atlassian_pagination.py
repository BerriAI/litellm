"""Capture the flat Rovo catalog on the trusted setup host, then run just the member's pagination check."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from atlassian_read import RovoCatalog
from mcp_native_read import DiscoveryError, hosted_mcp_enabled, reference_pages

NODE: Final = str(Path(__file__).with_name("test_atlassian_native_e2e.py")) + "::test_atlassian_paginated_read"
ROVO: Final = "https://mcp.atlassian.com/v2/mcp?tools=all"


def member_environment(inherited: Mapping[str, str], pages: tuple[tuple[str, ...], ...]) -> dict[str, str]:
    catalog: Final = RovoCatalog(captured_at=time.monotonic(), pages=pages)
    catalog.validated_names()
    return {
        **inherited,
        "E2E_MCP_ATLASSIAN_TOOL_PAGES": catalog.model_dump_json(),
        "PYTEST_ADDOPTS": "",
        "PYTHON_DOTENV_DISABLED": "1",
        # Older dotenv versions ignore PYTHON_DOTENV_DISABLED but respect override=False.
        "ATLASSIAN_QA": "",
    }


def main() -> None:
    if not hosted_mcp_enabled(os.environ) or os.environ.get("E2E_FIXTURE_MODE") != "live":
        raise SystemExit("Run outside CI with E2E_MCP_HOSTED=1 and E2E_FIXTURE_MODE=live")
    token: Final = os.environ.pop("ATLASSIAN_QA", "").strip()
    if not token:
        raise SystemExit("Atlassian setup requires ATLASSIAN_QA on the trusted host")
    if token == os.environ.get("E2E_MCP_ATLASSIAN_KEY", "").strip():
        raise SystemExit("Atlassian setup requires a separate LiteLLM member key")
    logging.disable(logging.CRITICAL)
    try:
        pages: Final = asyncio.run(reference_pages(ROVO, token))
        sys.stderr.write(f"Rovo reference: pages={len(pages)}, tools={sum(map(len, pages))}\n")
        env: Final = member_environment(os.environ, pages)
    except (DiscoveryError, ValueError) as exc:
        raise SystemExit(f"Atlassian setup: {exc}") from None
    os.execve(
        sys.executable,
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "--reruns", "0", NODE],
        env,
    )


if __name__ == "__main__":
    main()
