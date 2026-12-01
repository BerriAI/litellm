"""Each page is fetched by a fresh MCP streamable-HTTP session (initialize + one list call).
The derived client IP is set by the TCP source address (peer) or X-Forwarded-For (xff).
The same virtual key is used for every request.
Usage: python driver_min.py <gateway-base> <peer|xff> <key-file>
"""
import asyncio
import json
import sys
from pathlib import Path

import httpx
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp.types import PaginatedRequestParams

BASE, MODE, KEY = sys.argv[1].rstrip("/"), sys.argv[2], Path(sys.argv[3]).read_text().strip()
IPS = {
    "peer": {"A": "127.0.0.1", "B": "127.0.0.2", "C": "127.0.0.3"},
    "xff": {"A": "10.1.1.10", "B": "10.1.1.20", "C": "203.0.113.50"},
}[MODE]
METHODS = (
    ("tools/list", "list_tools", "tools"),
    ("prompts/list", "list_prompts", "prompts"),
    ("resources/list", "list_resources", "resources"),
    ("resources/templates/list", "list_resource_templates", "resource_templates"),
)


def client(ip):
    headers = {"Authorization": "Bearer " + KEY}
    transport = None
    if MODE == "peer":
        transport = httpx.AsyncHTTPTransport(local_address=ip)
    else:
        headers["X-Forwarded-For"] = ip
    return httpx.AsyncClient(headers=headers, transport=transport, timeout=60)


async def page(ip, method, cursor):
    async with client(ip) as http:
        async with streamable_http_client(BASE + "/mcp/", http_client=http) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                params = PaginatedRequestParams(cursor=cursor) if cursor else None
                try:
                    return {"result": await getattr(session, method)(params=params)}
                except MCPError as error:
                    return {"error": {"code": error.error.code, "message": error.error.message}}


def names(reply, field):
    return [item.name for item in getattr(reply["result"], field)]


async def main():
    for rpc, method, field in METHODS:
        seen, cursor, pages = [], None, 0
        while True:
            reply = await page(IPS["A"], method, cursor)
            if "error" in reply:
                break
            pages += 1
            seen += names(reply, field)
            cursor = reply["result"].next_cursor
            if not cursor:
                break
        print(rpc, "| full walk from A |", reply.get("error") or f"{pages} pages, {len(seen)} items, {len(set(seen))} unique")
        for label, second in (("unchanged IP", "A"), ("IP change, same server set", "B"), ("IP change removes a server", "C")):
            first = await page(IPS["A"], method, None)
            follow = await page(IPS[second], method, first["result"].next_cursor)
            observed = follow.get("error") or {"items": names(follow, field), "has_next_cursor": bool(follow["result"].next_cursor)}
            print(rpc, "|", label, "|", IPS["A"], "->", IPS[second], "|", json.dumps(observed))


asyncio.run(main())
