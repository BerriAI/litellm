"""Upstream header recorder for qa87.

/o/<path>  -> forwards to https://api.openai.com/<path>
/a/<path>  -> forwards to https://api.anthropic.com/<path>
/p/<path>  -> plugin echo: answers JSON with the trace headers it received
Every request is appended to a JSONL log with its trace headers (all values) and the qa mark found in body or URL.
Set RECORDER_DOWN=1 file flag (~/rig-qa87/recorder.down) to answer 503 for outage tests.
"""
import json, os, re, sys, time
from pathlib import Path
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

LOG = Path(sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/rig-qa87/logs/upstream.jsonl"))
DOWN = Path(os.path.expanduser("~/rig-qa87/recorder.down"))
MARK = re.compile(rb"qa-[0-9a-f]{12}")
TRACE = ("traceparent", "tracestate", "baggage", "x-b3-traceid", "x-litellm-trace-id")
UPSTREAMS = {"o": "https://api.openai.com", "a": "https://api.anthropic.com"}
HOP = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding"}
client = httpx.AsyncClient(timeout=httpx.Timeout(120.0))


def record(request: Request, body: bytes, kind: str, extra=None):
    marks = sorted({m.decode() for m in MARK.findall(body + str(request.url).encode())})
    rec = {
        "ts": time.time(),
        "kind": kind,
        "method": request.method,
        "path": request.url.path,
        "mark": marks[0] if marks else None,
        **{h: request.headers.getlist(h) for h in TRACE},
        **(extra or {}),
    }
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


async def relay(request: Request):
    prefix = request.path_params["prefix"]
    rest = request.path_params["rest"]
    body = await request.body()
    rec = record(request, body, prefix)
    if DOWN.exists():
        return JSONResponse({"error": "qa outage"}, status_code=503)
    if prefix == "p":
        return JSONResponse({"echo": True, "received": {h: request.headers.getlist(h) for h in TRACE}, "mark": rec["mark"]})
    url = f"{UPSTREAMS[prefix]}/{rest}"
    if request.url.query:
        url += "?" + request.url.query
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP]
    upstream = client.build_request(request.method, url, headers=headers, content=body)
    resp = await client.send(upstream, stream=True)
    out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-length", "transfer-encoding", "content-encoding", "connection")}

    async def gen():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()

    return StreamingResponse(gen(), status_code=resp.status_code, headers=out_headers)


app = Starlette(routes=[Route("/{prefix:str}/{rest:path}", relay, methods=["GET", "POST", "PUT", "DELETE", "PATCH"])])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
