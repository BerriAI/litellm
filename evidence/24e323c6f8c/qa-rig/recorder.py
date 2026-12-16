"""Upstream recorder: forwards /a/* to api.anthropic.com and /o/* to api.openai.com unchanged, answers /p/* itself
(a stand-in plugin backend: 200 {"plugin":"qa-echo","ok":true}, plus the header names it got), and logs only
the W3C trace headers and any literal x-pass-baggage or x-pass-traceparent it received plus any qa<12 hex> markers in the body. No other header is logged."""

import json
import re
import sys
import time

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

PORT = int(sys.argv[1])
LOG = sys.argv[2]
TARGETS = {"a": "https://api.anthropic.com", "o": "https://api.openai.com"}
MARK = re.compile(rb"qa[0-9a-f]{12}")
HOP = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "accept-encoding",
    "upgrade",
    "proxy-connection",
    "te",
    "trailer",
}
client = httpx.AsyncClient(timeout=180)


async def relay(request: Request) -> Response:
    path = request.url.path.lstrip("/")
    prefix, _, rest = path.partition("/")
    base = TARGETS.get(prefix)
    if base is None and prefix != "p":
        return Response(status_code=404)
    body = await request.body()
    record = {
        "t": time.time(),
        "path": "/" + rest,
        "traceparent": request.headers.getlist("traceparent"),
        "tracestate": request.headers.getlist("tracestate"),
        "baggage": request.headers.getlist("baggage"),
        "x_pass_baggage": request.headers.getlist("x-pass-baggage"),
        "x_pass_traceparent": request.headers.getlist("x-pass-traceparent"),
        "marks": sorted({m.decode() for m in MARK.findall(body)}),
    }
    if prefix == "p":
        record["path"] = "/p/" + rest
        record["header_names"] = sorted({k.lower() for k in request.headers.keys()})
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    if prefix == "p":
        return Response(content=b'{"plugin":"qa-echo","ok":true}', media_type="application/json")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    headers["accept-encoding"] = "identity"
    upstream = await client.send(
        client.build_request(request.method, base + "/" + rest, params=request.query_params, headers=headers, content=body),
        stream=True,
    )

    async def chunks():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    reply_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP and k.lower() != "content-encoding"}
    return StreamingResponse(chunks(), status_code=upstream.status_code, headers=reply_headers)


app = Starlette(routes=[Route("/{path:path}", relay, methods=["GET", "POST", "PUT", "DELETE", "PATCH"])])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
