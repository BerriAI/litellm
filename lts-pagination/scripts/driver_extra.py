"""Supplement to driver_min.py (same fresh-session-per-page client, peer mode).
Adds: another caller presenting the cursor, and an IP change that gains a server.
For each rejected continuation it reports how many list requests reached the upstream (from upstream.py's jsonl log).
Usage: python driver_extra.py <gateway-base> <caller-key-file> <other-caller-key-file> <upstream-jsonl>
"""
import asyncio
import json
import sys
from pathlib import Path

import httpx
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp.types import PaginatedRequestParams

BASE = sys.argv[1].rstrip("/")
CALLER, OTHER = (Path(p).read_text().strip() for p in sys.argv[2:4])
UPSTREAM_LOG = Path(sys.argv[4])
A, C = "127.0.0.1", "127.0.0.3"
METHODS = (
    ("tools/list", "list_tools"),
    ("prompts/list", "list_prompts"),
    ("resources/list", "list_resources"),
    ("resources/templates/list", "list_resource_templates"),
)


def upstream_lists():
    rows = (json.loads(line) for line in UPSTREAM_LOG.read_text().splitlines() if line.strip())
    return sum(1 for row in rows if "list" in json.dumps(row))


async def page(key, ip, method, cursor):
    http = httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, transport=httpx.AsyncHTTPTransport(local_address=ip), timeout=60
    )
    async with http:
        async with streamable_http_client(BASE + "/mcp/", http_client=http) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                params = PaginatedRequestParams(cursor=cursor) if cursor else None
                try:
                    return {"result": await getattr(session, method)(params=params)}
                except MCPError as error:
                    return {"error": {"code": error.error.code, "message": error.error.message}}


async def main():
    for rpc, method in METHODS:
        for label, first_key, first_ip, next_key, next_ip in (
            ("another caller presents the cursor", CALLER, A, OTHER, A),
            ("IP change gains a server", CALLER, C, CALLER, A),
        ):
            first = await page(first_key, first_ip, method, None)
            before = upstream_lists()
            follow = await page(next_key, next_ip, method, first["result"].next_cursor)
            await asyncio.sleep(0.3)
            observed = follow.get("error") or "next page"
            print(rpc, "|", label, "|", first_ip, "->", next_ip, "|", json.dumps(observed), "| upstream list calls:", upstream_lists() - before)


asyncio.run(main())
