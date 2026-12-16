"""cells9.py <leg> <proxy port> : the 24e323c6f8c round's cells, sent as the master key, then collected from the upstream
recorders and Jaeger. Runs on the VM.

Every cell but eq_* sends the caller context TP_C / TS_C / BAG_C below; eq_* send exactly the T_EQ / S_EQ / B_EQ that
/relay/eq and /relay/eq-plain configure. Each body carries a qa<12 hex> mark the recorder logs.

relay_forward        /relay/forward        forward_headers: true
relay_preserve       /relay/preserve       forward_headers: true, preserve_trace_context: true   <- headline
relay_preserve_plain /relay/preserve-plain preserve_trace_context: true
eq_fwd               /relay/eq             forward_headers: true,  headers traceparent/tracestate/baggage = caller's
eq_plain             /relay/eq-plain       forward_headers: false, same headers
anthropic            /anthropic/v1/messages (dummy key, upstream answers 401; only headers matter)
plugin               POST /plugin-proxy/qa-plugin/echo (general_settings.plugins -> recorder /p)          <- headline
plugin_notp          the same, with the caller's tracestate and baggage but no traceparent
plugin_badtp         the same, with a malformed caller traceparent BAD_TP plus the caller's tracestate and baggage
                     (each plugin cell also looks up, in Jaeger, the span the upstream traceparent names)
mcp_xh               /mcp: initialize, notifications/initialized, tools/call qa_math_xh-add with _meta.traceparent
                     META (qa_math_xh has extra_headers: ["traceparent", "baggage"])
admin_mcp            /admin/mcp: initialize, notifications/initialized, tools/list, tools/call list_keys with
                     _meta.traceparent META; then the SDK's tools/call span is looked up in Jaeger

Writes $RIG/cases/<leg>-{sent,observed}.jsonl with the raw header values the upstream saw."""

import asyncio
import json
import os
import re
import sys
import time
import uuid

import httpx

LEG, PORT = sys.argv[1], int(sys.argv[2])
RIG = os.path.expanduser("~/rigs/lit11969-qa9")
D = f"{RIG}/legs/{LEG}"
OUT = f"{RIG}/cases"
BASE = f"http://127.0.0.1:{PORT}"
MASTER = os.environ["QA_MASTER"]
JQ = "http://127.0.0.1:17382"
TP_C = "00-c0ffee00c0ffee00c0ffee00c0ffee00-00f067aa0ba902b7-01"
TS_C = "vendor=caller"
BAG_C = "user.id=user-from-caller,session.id=qa-caller-session"
T_EQ = "00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01"
S_EQ = "vendor=caller"
B_EQ = "route.eq=qa-equal-baggage"
BAD_TP = "00-zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz-zzzzzzzzzzzzzzzz-01"
PLUGIN_TP = {"plugin": TP_C, "plugin_notp": None, "plugin_badtp": BAD_TP}
CELLS = ["relay_forward", "relay_preserve", "relay_preserve_plain", "eq_fwd", "eq_plain", "anthropic", "plugin", "plugin_notp", "plugin_badtp", "mcp_xh", "admin_mcp"]
RELAY_PATH = {
    "relay_forward": "/relay/forward", "relay_preserve": "/relay/preserve", "relay_preserve_plain": "/relay/preserve-plain",
    "eq_fwd": "/relay/eq", "eq_plain": "/relay/eq-plain",
}
MCP_H = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-11-25"}


def rpc_body(resp: httpx.Response) -> dict:
    text = resp.text
    if "text/event-stream" in resp.headers.get("content-type", ""):
        datas = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        text = datas[-1] if datas else "{}"
    try:
        return json.loads(text) if text else {}
    except ValueError:
        return {"unparsed": text[:200]}


async def mcp_session(client: httpx.AsyncClient, path: str, h: dict) -> dict:
    r = await client.post(BASE + path, headers=h, json={"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "qa", "version": "1"}}})
    sid = r.headers.get("mcp-session-id")
    s = {**h, "MCP-Session-Id": sid} if sid else dict(h)
    await client.post(BASE + path, headers=s, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return {"init_status": r.status_code, "session_id_issued": sid is not None, "headers": s}


async def send(client: httpx.AsyncClient, name: str) -> dict:
    m = "qa" + uuid.uuid4().hex[:12]
    eq = name.startswith("eq_")
    tp, ts, bag = (T_EQ, S_EQ, B_EQ) if eq else (PLUGIN_TP[name] if name in PLUGIN_TP else TP_C, TS_C, BAG_C)
    h = {"Authorization": f"Bearer {MASTER}", "Content-Type": "application/json", "tracestate": ts, "baggage": bag}
    if tp is not None:
        h["traceparent"] = tp
    rec: dict = {"cell": name, "mark": m, "sent_tp": tp, "sent_ts": ts, "sent_baggage": bag}
    prompt = f"Reply with one word. {m}"
    rec["t0"] = time.time()
    if name in RELAY_PATH:
        rec["path"] = RELAY_PATH[name]
        rec["body"] = {"model": "gpt-5.4-nano", "max_completion_tokens": 16, "messages": [{"role": "user", "content": prompt}]}
        resp = await client.post(BASE + rec["path"], json=rec["body"], headers=h)
    elif name == "anthropic":
        rec["path"] = "/anthropic/v1/messages"
        rec["body"] = {"model": "claude-haiku-4-5", "max_tokens": 8, "messages": [{"role": "user", "content": prompt}]}
        resp = await client.post(BASE + rec["path"], json=rec["body"], headers={**h, "anthropic-version": "2023-06-01"})
    elif name in PLUGIN_TP:
        rec["path"] = "/plugin-proxy/qa-plugin/echo"
        rec["body"] = {"note": prompt}
        resp = await client.post(BASE + rec["path"], json=rec["body"], headers=h)
        rec["plugin_reply"] = resp.text[:100]
    elif name in ("mcp_xh", "admin_mcp"):
        path = "/mcp" if name == "mcp_xh" else "/admin/mcp"
        rec["path"] = path
        rec["meta_tp"] = f"00-{uuid.uuid4().hex}-2222222222222222-01"
        sess = await mcp_session(client, path, {**h, **MCP_H})
        rec["init_status"], rec["session_id_issued"] = sess["init_status"], sess["session_id_issued"]
        if name == "mcp_xh":
            rec["a"] = int(uuid.uuid4().int % 100000)
            tool, args = "qa_math_xh-add", {"a": rec["a"], "b": 1}
        else:
            lr = await client.post(BASE + path, headers=sess["headers"], json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            names = [t.get("name") for t in ((rpc_body(lr).get("result") or {}).get("tools") or [])]
            rec["tools_list_status"], rec["tool_count"] = lr.status_code, len(names)
            tool = "list_keys" if "list_keys" in names else next((n for n in names if n and n.startswith("list")), names[0] if names else "list_keys")
            args = {}
        rec["tool"] = tool
        rec["t_call"] = time.time()
        resp = await client.post(BASE + path, headers=sess["headers"], json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": args, "_meta": {"traceparent": rec["meta_tp"]}}})
        body = rpc_body(resp)
        result = body.get("result") or {}
        rec["rpc_error"] = body.get("error")
        rec["tool_is_error"] = result.get("isError")
        rec["tool_ok"] = (f'"text":"{rec["a"] + 1}"' in resp.text.replace(" ", "")) if name == "mcp_xh" else (resp.status_code == 200 and not body.get("error") and result.get("isError") is not True)
    else:
        raise ValueError(name)
    rec["t1"] = time.time()
    rec["status"] = resp.status_code
    rec["traceresponse"] = resp.headers.get("traceresponse")
    return rec


def jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path) if x.strip()]


def trace_of(tp) -> str | None:
    return tp.split("-")[1] if tp and tp.count("-") == 3 else None


def sdk_spans(rec: dict, client: httpx.Client) -> list:
    """The MCP SDK's server span for this call (`tools/call <tool>` in the leg's own service, in the call's time window),
    with its trace ID classified and the root(s) of that trace."""
    out = []
    for _ in range(15):
        r = client.get(f"{JQ}/api/traces", params={"service": f"qa9-{LEG}", "start": int((rec["t_call"] - 2) * 1e6), "end": int((rec["t1"] + 5) * 1e6), "limit": 200})
        data = r.json().get("data") if r.status_code == 200 else None
        for t in data or []:
            services = {k: v["serviceName"] for k, v in t["processes"].items()}
            for s in t["spans"]:
                if (
                    s["operationName"] == f"tools/call {rec['tool']}"
                    and services.get(s["processID"]) == f"qa9-{LEG}"
                    and rec["t_call"] - 2 <= s["startTime"] / 1e6 <= rec["t1"] + 2
                ):
                    out.append({"span": s["operationName"], "trace_id": s["traceID"], "span_id": s["spanID"], "parent": next((ref["spanID"] for ref in s.get("references") or []), None)})
        if out:
            break
        time.sleep(3)
    meta, caller, proxy = trace_of(rec["meta_tp"]), trace_of(rec.get("sent_tp")), trace_of(rec.get("traceresponse"))
    for o in out:
        tid = o["trace_id"].rjust(32, "0")
        r = client.get(f"{JQ}/api/traces/{o['trace_id']}")
        t = (r.json().get("data") or [{}])[0] if r.status_code == 200 else {}
        procs = {k: v["serviceName"] for k, v in (t.get("processes") or {}).items()}
        ids = {s["spanID"] for s in t.get("spans") or []}
        roots = [s for s in t.get("spans") or [] if not any(ref["spanID"] in ids for ref in s.get("references") or [])]
        o["trace_roots"] = [
            f"{s['operationName']}" + ("" if not s.get("references") else f" (parent {s['references'][0]['spanID']} not in trace)")
            for s in roots
            if procs.get(s["processID"]) == f"qa9-{LEG}"
        ][:4]
        own_server_root = any(procs.get(s["processID"]) == f"qa9-{LEG}" and s["operationName"].startswith("POST /") and not s.get("references") for s in roots)
        o["trace_is"] = (
            "_meta trace" if tid == meta
            else "caller trace" if tid == caller
            else "proxy trace" if tid == proxy or own_server_root
            else "other"
        )
    return out


def upstream_span(tp: str, client: httpx.Client) -> dict:
    """The span a W3C traceparent names, looked up in Jaeger: its service, operation, parent, and whether it roots its trace."""
    if not tp or not re.fullmatch(r"[0-9a-f]{2}-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}", tp):
        return {"found": False, "why": "not a W3C traceparent"}
    parts = tp.split("-")
    for _ in range(10):
        r = client.get(f"{JQ}/api/traces/{parts[1]}")
        t = (r.json().get("data") or [None])[0] if r.status_code == 200 else None
        if t:
            procs = {k: v["serviceName"] for k, v in t["processes"].items()}
            for sp in t["spans"]:
                if sp["spanID"] == parts[2]:
                    refs = sp.get("references") or []
                    return {"found": True, "service": procs.get(sp["processID"]), "operation": sp["operationName"], "parent": refs[0]["spanID"] if refs else None, "spans_in_trace": len(t["spans"])}
        time.sleep(2)
    return {"found": False, "why": "span not in Jaeger"}


def collect(rec: dict) -> dict:
    o = {k: rec.get(k) for k in ("cell", "path", "status", "traceresponse", "tool", "tool_ok", "init_status", "session_id_issued", "rpc_error", "tool_is_error", "tool_count", "plugin_reply")}
    o = {k: v for k, v in o.items() if v is not None or k in ("cell", "path", "status")}
    if rec["cell"] == "mcp_xh":
        hits = [r for r in jsonl(f"{D}/mcp_xh.jsonl") if r.get("method") == "tools/call" and ((r.get("params") or {}).get("arguments") or {}).get("a") == rec["a"]]
        o["upstream_meta"] = [((r.get("params") or {}).get("_meta") or {}) for r in hits]
    elif rec["cell"] == "admin_mcp":
        hits = []
    else:
        hits = [r for r in jsonl(f"{D}/upstream.jsonl") if rec["mark"] in (r.get("marks") or [])]
        if rec["cell"] in PLUGIN_TP:
            o["sent_tp"] = rec.get("sent_tp")
            o["plugin_header_names"] = [r.get("header_names") for r in hits]
            with httpx.Client(timeout=30, trust_env=False) as c:
                o["upstream_tp_span"] = [upstream_span(v, c) for r in hits for v in r["traceparent"]]
    if rec["cell"] != "admin_mcp":
        o["upstream_requests"] = len(hits)
        o["raw_traceparent"] = [r["traceparent"] for r in hits]
        o["raw_tracestate"] = [r["tracestate"] for r in hits]
        o["raw_baggage"] = [r["baggage"] for r in hits]
    if rec["cell"] in ("mcp_xh", "admin_mcp"):
        with httpx.Client(timeout=30, trust_env=False) as c:
            o["sdk_spans"] = sdk_spans(rec, c)
        o["meta_tp"] = rec["meta_tp"]
    return o


async def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        for name in CELLS:
            try:
                rows.append(await send(client, name))
            except Exception as e:
                rows.append({"cell": name, "exception": f"{type(e).__name__}: {e}"})
            print(json.dumps({k: rows[-1].get(k) for k in ("cell", "status", "exception", "tool_ok")}), flush=True)
    with open(f"{OUT}/{LEG}-sent.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    time.sleep(8)
    with open(f"{OUT}/{LEG}-observed.jsonl", "w") as fh:
        for r in rows:
            o = collect(r) if "exception" not in r else r
            fh.write(json.dumps(o) + "\n")
            print(json.dumps(o)[:600], flush=True)


asyncio.run(main())
