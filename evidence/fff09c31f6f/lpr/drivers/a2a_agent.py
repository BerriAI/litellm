"""a2a_agent.py <port> <log.jsonl>: a minimal A2A 0.3 JSON-RPC agent for the rig. Serves its agent card at the well-known
paths and answers message/send with one agent message. Every request is logged as one JSON line (path and headers,
credential headers redacted) in the same shape the forwarding recorder writes."""
import json
import os
import sys
import time

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

PORT, LOG = int(sys.argv[1]), sys.argv[2]
SECRET = ("authorization", "api-key", "token", "secret", "cookie")


def log(request: Request, body: bytes) -> None:
    headers = {k: (f"<redacted len={len(v)}>" if any(m in k.lower() for m in SECRET) else v)
               for k, v in request.headers.items()}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "method": request.method, "path": request.url.path,
                            "headers": headers, "body": body.decode("utf-8", "replace")}) + "\n")


def card() -> dict:
    return {"protocolVersion": "0.3.0", "name": f"lpr-agent-{PORT}", "description": "rig agent",
            "url": f"http://127.0.0.1:{PORT}/", "version": "1.0.0", "capabilities": {"streaming": False},
            "defaultInputModes": ["text"], "defaultOutputModes": ["text"], "skills": []}


async def agent_card(request: Request) -> JSONResponse:
    log(request, b"")
    return JSONResponse(card())


async def jsonrpc(request: Request) -> JSONResponse:
    body = await request.body()
    log(request, body)
    try:
        rid = json.loads(body).get("id", "1")
    except Exception:
        rid = "1"
    return JSONResponse({"jsonrpc": "2.0", "id": rid, "result": {
        "kind": "message", "role": "agent", "messageId": f"m-{time.time_ns()}", "parts": [{"kind": "text", "text": "pong"}]}})


os.close(os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))
app = Starlette(routes=[
    Route("/.well-known/agent-card.json", agent_card, methods=["GET"]),
    Route("/.well-known/agent.json", agent_card, methods=["GET"]),
    Route("/", jsonrpc, methods=["POST"]),
])
print(f"a2a agent listening on 127.0.0.1:{PORT}", flush=True)
uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
