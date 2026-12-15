"""collect.py <leg> <proxy port> <jaeger query port> -> legs/<leg>/observed.json

For each case in cases.json: the trace the proxy exported (Jaeger API, the operator's trace backend), what the
upstream received (recorder and MCP upstream logs, trace headers only), the spend log row's session_id through
/spend/logs, and the Langfuse Cloud trace for the named-trace case. IDs are classified, never compared raw."""

import base64
import json
import os
import sys
import time

import httpx

LEG, PORT, JQ = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = f"./legs/{LEG}"
SERVICE = f"qa-{LEG}"
CALLER_SPAN = "00f067aa0ba902b7"
META_SPAN = "2222222222222222"
KEY = os.environ["LITELLM_MASTER_KEY"]
cases = json.load(open(f"{D}/cases.json"))
jc = httpx.Client(base_url=f"http://127.0.0.1:{JQ}", timeout=30, trust_env=False)
pc = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=60, trust_env=False, headers={"Authorization": f"Bearer {KEY}"})


def jaeger_trace(trace_id: str | None) -> list[dict]:
    if not trace_id:
        return []
    r = jc.get(f"/api/traces/{trace_id}")
    if r.status_code != 200:
        return []
    spans = []
    for t in r.json().get("data") or []:
        procs = t.get("processes", {})
        for s in t["spans"]:
            if procs.get(s["processID"], {}).get("serviceName") == SERVICE:
                spans.append(s)
    return spans


def traces_by_call_id(call_id: str) -> list[str]:
    r = jc.get("/api/traces", params={"service": SERVICE, "tags": json.dumps({"litellm.call_id": call_id}), "lookback": "2h", "limit": 20})
    return sorted({t["traceID"] for t in (r.json().get("data") or [])}) if r.status_code == 200 else []


def tag(s: dict, k: str):
    return next((t["value"] for t in s.get("tags", []) if t["key"] == k), None)


def tree(spans: list[dict]) -> list[list[str]]:
    by_id = {s["spanID"]: s for s in spans}
    out = []
    for s in spans:
        refs = [r for r in s.get("references", []) if r["refType"] == "CHILD_OF"]
        if not refs:
            parent = "ROOT"
        else:
            pid = refs[0]["spanID"]
            parent = by_id[pid]["operationName"] if pid in by_id else {CALLER_SPAN: "CALLER", META_SPAN: "META"}.get(pid, "EXTERNAL")
        out.append([s["operationName"], str(tag(s, "span.kind")), parent])
    return sorted(out)


def attr_keys(spans: list[dict]) -> dict[str, list[str]]:
    keys: dict[str, set] = {}
    for s in spans:
        keys.setdefault(s["operationName"], set()).update(t["key"] for t in s.get("tags", []))
    return {k: sorted(v) for k, v in sorted(keys.items())}


def classify(trace: str | None, rec: dict, proxy_trace: str | None) -> str:
    if trace is None:
        return "none"
    if trace == rec.get("caller_trace"):
        return "caller"
    if trace == proxy_trace:
        return "proxy"
    if trace == rec.get("explicit_trace"):
        return "explicit"
    if trace == rec.get("meta_trace"):
        return "meta"
    return "other"


def parse_tp(value: str) -> tuple[str, str, str] | None:
    parts = value.split("-")
    return (parts[1], parts[2], parts[3]) if len(parts) == 4 else None


def lines(path: str) -> list[dict]:
    try:
        return [json.loads(x) for x in open(path)]
    except FileNotFoundError:
        return []


upstream = lines(f"{D}/upstream.jsonl")
mcp = lines(f"{D}/mcp.jsonl")
lf_host = os.environ.get("LANGFUSE_HOST", "").strip('"')
lf_auth = "Basic " + base64.b64encode(f"{os.environ.get('LANGFUSE_PUBLIC_KEY', '')}:{os.environ.get('LANGFUSE_SECRET_KEY', '')}".encode()).decode()


def langfuse_has(trace_hex: str, wait: float) -> bool:
    deadline = time.time() + wait
    while True:
        r = httpx.get(f"{lf_host}/api/public/traces/{trace_hex}", headers={"Authorization": lf_auth}, timeout=30)
        if r.status_code == 200:
            return True
        if time.time() > deadline:
            return False
        time.sleep(10)


observed = []
for rec in cases:
    if "exception" in rec:
        observed.append(rec)
        continue
    o = {k: rec[k] for k in ("case", "path", "status", "header_names", "body") if k in rec}
    tr = parse_tp(rec["traceresponse"]) if rec.get("traceresponse") else None
    proxy_trace = tr[0] if tr else None
    o["traceresponse"] = None if tr is None else {"trace": classify(tr[0], rec, None) if tr[0] != rec.get("caller_trace") else "caller", "flags": tr[2]}
    if tr is not None and o["traceresponse"]["trace"] == "other":
        o["traceresponse"]["trace"] = "new"
    by_call = traces_by_call_id(rec["call_id"]) if rec.get("call_id") else []
    if proxy_trace is None and len(by_call) == 1:
        proxy_trace = by_call[0]
    o["exported_traces_for_call_id"] = [("caller" if t == rec.get("caller_trace") else "traceresponse" if t == proxy_trace else "other") for t in by_call]
    spans = jaeger_trace(proxy_trace)
    o["proxy_trace_tree"] = tree(spans)
    o["attr_keys"] = attr_keys(spans)
    servers = [s for s in spans if tag(s, "span.kind") == "server" and tag(s, "litellm.call_id") == rec.get("call_id")]
    o["server_span_parent"] = tree(servers)[0][2] if servers else None
    o["spans_under_caller_trace"] = len(jaeger_trace(rec.get("caller_trace"))) if rec.get("caller_trace") else None
    if rec.get("mark"):
        ups = [u for u in upstream if rec["mark"] in u["marks"]]
        o["upstream"] = []
        for u in ups:
            tps = [parse_tp(v) for v in u["traceparent"]]
            o["upstream"].append({
                "path": u["path"],
                "traceparent": [None if p is None else {"trace": classify(p[0], rec, proxy_trace), "span_is_caller": p[1] == CALLER_SPAN, "flags": p[2]} for p in tps],
                "tracestate": u["tracestate"],
                "baggage": u["baggage"],
            })
    if rec["case"] == "mcp_call":
        calls = [m for m in mcp if m.get("method") == "tools/call" and (m.get("params") or {}).get("arguments", {}).get("a") == rec.get("a")]
        o["mcp_upstream"] = [{"traceparent": [{"trace": classify(p[0], rec, proxy_trace), "span_is_caller": p[1] == CALLER_SPAN} for p in map(parse_tp, c["traceparent"]) if p], "tracestate": c["tracestate"], "baggage": c["baggage"]} for c in calls]
        o["spans_under_meta_trace"] = len(jaeger_trace(rec.get("meta_trace")))
        meta_spans = jaeger_trace(rec.get("meta_trace"))
        o["mcp_sdk_server_spans"] = {
            "in_proxy_trace": [row for row in tree(spans) if row[0].startswith("tools/call") and row[1] == "server"],
            "in_meta_trace": [row for row in tree(meta_spans) if row[0].startswith("tools/call") and row[1] == "server"],
        }
        o["meta_trace_tree"] = tree(meta_spans)
        o["team_attr_on_spans"] = sorted({s["operationName"] for s in spans + meta_spans if tag(s, "litellm.team.id") == "team-from-meta"})
    if rec["case"] in ("chat", "langfuse_named") and rec.get("call_id"):
        session = None
        for _ in range(12):
            r = pc.get("/spend/logs", params={"request_id": rec["call_id"]})
            rows = r.json() if r.status_code == 200 else []
            rows = rows if isinstance(rows, list) else rows.get("data", []) if isinstance(rows, dict) else []
            if rows:
                session = rows[0].get("session_id")
                break
            time.sleep(10)
        o["spend_session_id"] = "caller" if session == rec.get("caller_trace") else "proxy" if session == proxy_trace else ("none" if session is None else "other")
    if rec["case"] == "langfuse_named":
        o["langfuse_named_trace_exists"] = langfuse_has(rec["named"], 150)
        o["langfuse_caller_trace_exists"] = langfuse_has(rec["caller_trace"], 20)
        o["langfuse_proxy_trace_exists"] = langfuse_has(proxy_trace, 20) if proxy_trace and proxy_trace != rec["caller_trace"] else None
        o["named_vs_proxy"] = "same" if proxy_trace == rec["named"] else "different"
    observed.append(o)

json.dump(observed, open(f"{D}/observed.json", "w"), indent=1)
print(f"wrote {D}/observed.json with {len(observed)} cases")
