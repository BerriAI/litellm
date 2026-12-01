"""Forwards every request to the gateway unchanged except for the TCP source address:
  mode=fixed  every request leaves from IP A
  mode=flip   requests whose JSON-RPC params carry a cursor leave from IP B, all others from IP A
Usage: python lb_shim.py <listen-port> <gateway-base> <fixed|flip> <jsonl-log>
"""
import json
import sys
import time

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

PORT, TARGET, MODE = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
LOG = open(sys.argv[4], "a", buffering=1)
IP_A, IP_B = "127.0.0.1", "127.0.0.2"
clients = {ip: httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(local_address=ip), timeout=120) for ip in (IP_A, IP_B)}
HOP = {"host", "content-length", "transfer-encoding", "connection", "content-encoding", "accept-encoding"}


def parse(text):
    for line in text.splitlines():
        if line.startswith("data:"):
            text = line[5:]
    try:
        return json.loads(text)
    except ValueError:
        return None


async def forward(request: Request) -> Response:
    raw = await request.body()
    body = parse(raw.decode() or "null")
    params = (body.get("params") or {}) if isinstance(body, dict) else {}
    has_cursor = bool(params.get("cursor"))
    ip = IP_B if (MODE == "flip" and has_cursor) else IP_A
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    upstream = await clients[ip].request(
        request.method, TARGET + request.url.path + ("?" + request.url.query if request.url.query else ""), headers=headers, content=raw
    )
    reply = parse(upstream.text)
    result = reply.get("result") if isinstance(reply, dict) else None
    LOG.write(
        json.dumps(
            {
                "ts": round(time.time(), 3),
                "http": request.method,
                "path": request.url.path,
                "rpc": body.get("method") if isinstance(body, dict) else None,
                "request_has_cursor": has_cursor,
                "source_ip_to_gateway": ip,
                "status": upstream.status_code,
                "rpc_error": reply.get("error") if isinstance(reply, dict) else None,
                "result_counts": {k: len(v) for k, v in result.items() if isinstance(v, list)} if isinstance(result, dict) else None,
                "response_has_next_cursor": bool(result.get("nextCursor")) if isinstance(result, dict) else None,
            }
        )
        + "\n"
    )
    return Response(
        upstream.content,
        status_code=upstream.status_code,
        headers={k: v for k, v in upstream.headers.items() if k.lower() not in HOP},
    )


app = Starlette(routes=[Route("/{path:path}", forward, methods=["GET", "POST", "DELETE", "OPTIONS"])])
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
