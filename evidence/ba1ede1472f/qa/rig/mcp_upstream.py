"""A real MCP server (mcp SDK MCPServer, streamable HTTP) that records the HTTP trace headers and the tools/call _meta it receives."""
import json, os, re, sys, time
from pathlib import Path
from mcp.server.mcpserver import MCPServer

LOG = Path(os.path.expanduser("~/rig-qa87/logs/mcp_upstream.jsonl"))
server = MCPServer("qa87-math")


@server.tool()
def add(a: int, b: int, note: str = "") -> int:
    """Add two integers."""
    return a + b


inner = server.streamable_http_app(stateless_http=True, json_response=True)
MARK = re.compile(rb"qa-[0-9a-f]{12}")


async def app(scope, receive, send):
    if scope["type"] != "http":
        return await inner(scope, receive, send)
    headers = {}
    for k, v in scope.get("headers", []):
        headers.setdefault(k.decode().lower(), []).append(v.decode())
    chunks = []
    more = True
    while more:
        msg = await receive()
        chunks.append(msg.get("body", b""))
        more = msg.get("more_body", False)
    body = b"".join(chunks)
    try:
        parsed = json.loads(body) if body else None
    except Exception:
        parsed = None
    method = parsed.get("method") if isinstance(parsed, dict) else None
    meta = (parsed.get("params") or {}).get("_meta") if isinstance(parsed, dict) and isinstance(parsed.get("params"), dict) else None
    m = MARK.findall(body)
    with LOG.open("a") as f:
        f.write(json.dumps({"ts": time.time(), "method": method, "mark": m[0].decode() if m else None,
                            "traceparent": headers.get("traceparent", []), "tracestate": headers.get("tracestate", []),
                            "baggage": headers.get("baggage", []), "meta": meta}) + "\n")
    sent = False

    async def replay():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    await inner(scope, replay, send)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
