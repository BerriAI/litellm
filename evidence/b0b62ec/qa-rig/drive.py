"""drive.py <leg> <proxy port> -> legs/<leg>/cases.json

Sends every case of the matrix to one proxy with a fresh caller trace context, records what the caller saw
(status, header names, traceresponse, call id, a body summary). Collection from the sinks is collect.py."""

import asyncio
import json
import os
import sys
import time
import uuid

import httpx

LEG, PORT = sys.argv[1], int(sys.argv[2])
ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else None
BASE = f"http://127.0.0.1:{PORT}"
KEY = os.environ["LITELLM_MASTER_KEY"]
CALLER_SPAN = "00f067aa0ba902b7"
CALLER_STATE = "vendor=caller"
OUT = f"./legs/{LEG}/cases.json"


def hexid(n: int = 32) -> str:
    return uuid.uuid4().hex[:n] if n <= 32 else (uuid.uuid4().hex + uuid.uuid4().hex)[:n]


def mark() -> str:
    return "qa" + uuid.uuid4().hex[:12]


def tp(trace: str, flags: str = "01") -> str:
    return f"00-{trace}-{CALLER_SPAN}-{flags}"


def summarize(resp: httpx.Response, stream: bool = False) -> object:
    ctype = resp.headers.get("content-type", "")
    if stream or "event-stream" in ctype:
        text = resp.text
        return {"events": text.count("data:"), "done": "[DONE]" in text or "message_stop" in text}
    try:
        body = resp.json()
    except ValueError:
        return {"raw": resp.text[:200]}
    if isinstance(body, dict):
        out: dict[str, object] = {"keys": sorted(body)}
        if "error" in body:
            err = body["error"]
            out["error"] = err if isinstance(err, str) else {k: (str(v)[:160]) for k, v in err.items()} if isinstance(err, dict) else str(err)[:160]
        if "choices" in body:
            out["text"] = (body["choices"][0].get("message") or {}).get("content")
        if body.get("type") == "message":
            out["text"] = "".join(c.get("text", "") for c in body.get("content", []))
        if "output" in body:
            out["status"] = body.get("status")
        if "data" in body and isinstance(body["data"], list):
            out["n"] = len(body["data"])
        if "result" in body:
            out["result"] = body["result"]
        return out
    return {"type": type(body).__name__}


async def send(client: httpx.AsyncClient, name: str, method: str, path: str, *, body=None, headers=None, key=KEY,
               stream=False, caller=None, extra=None) -> dict:
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", **(headers or {})}
    started = time.time()
    resp = await client.request(method, BASE + path, json=body, headers=h)
    rec = {
        "case": name,
        "path": path,
        "status": resp.status_code,
        "header_names": sorted({k.lower() for k in resp.headers.keys()}),
        "traceresponse": resp.headers.get("traceresponse"),
        "call_id": resp.headers.get("x-litellm-call-id"),
        "caller_trace": caller,
        "sent_trace_headers": {k: v for k, v in (headers or {}).items() if "trace" in k.lower() or k.lower() == "baggage"},
        "body": summarize(resp, stream),
        "elapsed": round(time.time() - started, 2),
        **(extra or {}),
    }
    return rec


def chat_body(m: str, **kw) -> dict:
    return {"model": "live-nano", "max_tokens": 32, "messages": [{"role": "user", "content": f"Reply with one word. {m}"}], **kw}


def msg_body(m: str, model: str = "live-nano") -> dict:
    return {"model": model, "max_tokens": 32, "messages": [{"role": "user", "content": f"Reply with one word. {m}"}]}


def oai_body(m: str) -> dict:
    return {"model": "gpt-5.4-nano", "max_completion_tokens": 32, "messages": [{"role": "user", "content": f"Reply with one word. {m}"}]}


async def case(client, name):
    t = hexid()
    m = mark()
    std = {"traceparent": tp(t), "tracestate": CALLER_STATE}
    x = {"mark": m}
    if name == "chat":
        return await send(client, name, "POST", "/v1/chat/completions", body=chat_body(m), headers=std, caller=t, extra=x)
    if name == "chat_stream":
        return await send(client, name, "POST", "/v1/chat/completions", body=chat_body(m, stream=True), headers=std, caller=t, stream=True, extra=x)
    if name == "messages":
        return await send(client, name, "POST", "/v1/messages", body=msg_body(m), headers=std, caller=t, extra=x)
    if name == "messages_stream":
        return await send(client, name, "POST", "/v1/messages", body={**msg_body(m), "stream": True}, headers=std, caller=t, stream=True, extra=x)
    if name == "responses":
        return await send(client, name, "POST", "/v1/responses", body={"model": "live-nano", "input": f"Reply with one word. {m}", "max_output_tokens": 16}, headers=std, caller=t, extra=x)
    if name == "embeddings":
        return await send(client, name, "POST", "/v1/embeddings", body={"model": "oai-embed", "input": f"embed {m}"}, headers=std, caller=t, extra=x)
    if name in ("relay_forward", "relay_plain", "relay_preserve"):
        return await send(client, name, "POST", "/relay/" + name.split("_")[1], body=oai_body(m), headers=std, caller=t, extra=x)
    if name == "relay_forward_xpass_own":
        h = {**std, "x-pass-traceparent": tp(t), "x-pass-tracestate": "vendor=explicit"}
        return await send(client, name, "POST", "/relay/forward", body=oai_body(m), headers=h, caller=t, extra=x)
    if name == "relay_plain_xpass_other":
        other = hexid()
        h = {**std, "x-pass-traceparent": tp(other), "x-pass-tracestate": "vendor=explicit"}
        return await send(client, name, "POST", "/relay/plain", body=oai_body(m), headers=h, caller=t, extra={**x, "explicit_trace": other})
    if name == "openai_builtin":
        return await send(client, name, "POST", "/openai/v1/chat/completions", body=oai_body(m), headers=std, caller=t, extra=x)
    if name == "chat_no_traceparent":
        return await send(client, name, "POST", "/v1/chat/completions", body=chat_body(m), headers={}, caller=None, extra=x)
    if name == "chat_unsampled":
        return await send(client, name, "POST", "/v1/chat/completions", body=chat_body(m), headers={"traceparent": tp(t, "00"), "tracestate": CALLER_STATE}, caller=t, extra=x)
    if name == "chat_malformed":
        return await send(client, name, "POST", "/v1/chat/completions", body=chat_body(m), headers={"traceparent": f"00-{t[:30]}zz-{CALLER_SPAN}-01"}, caller=None, extra=x)
    if name == "chat_401":
        return await send(client, name, "POST", "/v1/chat/completions", body=chat_body(m), headers=std, key="sk-not-a-real-key", caller=t, extra=x)
    if name == "chat_404_model":
        return await send(client, name, "POST", "/v1/chat/completions", body={**chat_body(m), "model": "no-such-model"}, headers=std, caller=t, extra=x)
    if name == "models":
        return await send(client, name, "GET", "/v1/models", headers=std, caller=t, extra=x)
    if name == "langfuse_named":
        named = uuid.uuid4()
        return await send(client, name, "POST", "/v1/chat/completions", body=chat_body(m, metadata={"trace_id": str(named)}), headers=std, caller=t, extra={**x, "named": named.hex})
    if name == "mcp_call":
        meta_trace = hexid()
        a = int(uuid.uuid4().int % 100000)
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "qa_math-add",
                "arguments": {"a": a, "b": 1},
                "_meta": {"traceparent": f"00-{meta_trace}-2222222222222222-01", "tracestate": "vendor=meta", "baggage": "litellm.team.id=team-from-meta"},
            },
        }
        h = {**std, "Accept": "application/json, text/event-stream"}
        rec = await send(client, name, "POST", "/mcp", body=body, headers=h, caller=t, extra={"meta_trace": meta_trace, "a": a})
        return rec
    raise ValueError(name)


CASES = [
    "chat", "chat_stream", "messages", "messages_stream", "responses", "embeddings",
    "relay_forward", "relay_plain", "relay_preserve", "relay_forward_xpass_own", "relay_plain_xpass_other",
    "openai_builtin", "chat_no_traceparent", "chat_unsampled", "chat_malformed", "chat_401", "chat_404_model",
    "models", "langfuse_named", "mcp_call",
]


async def main() -> None:
    results = []
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        for name in CASES:
            if ONLY and name not in ONLY:
                continue
            try:
                results.append(await case(client, name))
            except Exception as e:  # recorded, never hidden
                results.append({"case": name, "exception": f"{type(e).__name__}: {e}"})
            print(json.dumps({k: results[-1].get(k) for k in ("case", "status", "traceresponse", "caller_trace")}), flush=True)
        # burst: 20 concurrent chats, alternating routes, each with its own caller trace
        if not ONLY or "burst" in ONLY:
            async def one(i):
                t = hexid(); m = mark()
                kind = ("chat", "messages")[i % 2]
                path = "/v1/chat/completions" if kind == "chat" else "/v1/messages"
                body = chat_body(m) if kind == "chat" else msg_body(m)
                return await send(client, f"burst_{i:02d}_{kind}", "POST", path, body=body, headers={"traceparent": tp(t), "tracestate": CALLER_STATE}, caller=t, extra={"mark": m})
            burst = await asyncio.gather(*(one(i) for i in range(20)), return_exceptions=True)
            for r in burst:
                results.append(r if isinstance(r, dict) else {"case": "burst", "exception": repr(r)})
            print(json.dumps({"burst_statuses": sorted(str(r.get("status")) if isinstance(r, dict) else "exc" for r in burst)}), flush=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)


asyncio.run(main())
