"""A real MCP server (streamable HTTP, stateless) with an `add` tool. Logs, per inbound HTTP request, only the W3C
trace headers it received and the JSON-RPC method, tool name and arguments."""

import json
import sys
import time

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

PORT = int(sys.argv[1])
LOG = sys.argv[2]

service = MCPServer("qa-math")


@service.tool()
def add(a: int, b: int) -> str:
    """Add two integers."""
    return str(a + b)


inner = service.streamable_http_app(
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


async def app(scope, receive, send):
    if scope["type"] != "http":
        await inner(scope, receive, send)
        return
    headers = {}
    for k, v in scope["headers"]:
        headers.setdefault(k.decode().lower(), []).append(v.decode())
    chunks = []
    more = True
    while more:
        message = await receive()
        chunks.append(message.get("body", b""))
        more = message.get("more_body", False)
    body = b"".join(chunks)
    try:
        parsed = json.loads(body) if body else None
    except ValueError:
        parsed = None
    record = {
        "t": time.time(),
        "path": scope["path"],
        "traceparent": headers.get("traceparent", []),
        "tracestate": headers.get("tracestate", []),
        "baggage": headers.get("baggage", []),
        "method": parsed.get("method") if isinstance(parsed, dict) else None,
        "params": (parsed.get("params") or {}) if isinstance(parsed, dict) else None,
    }
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    sent = False

    async def replay():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    await inner(scope, replay, send)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
