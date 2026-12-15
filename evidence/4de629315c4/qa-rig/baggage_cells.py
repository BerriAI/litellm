"""baggage_cells.py <drive|collect> <leg> <proxy port> [jaeger query port]

drive:   mints a real team and a virtual key in it on this leg's proxy (once), then sends each baggage cell with a
         fresh caller `baggage` header and a fresh caller `traceparent`, as that key, and records what the caller saw.
collect: for each cell, reads every span of the request's trace from Jaeger (the operator's trace backend) and its
         identity attributes, the Mixpanel sink's user.id, /spend/logs session_id and request_tags, and the Langfuse
         trace's sessionId. Also searches the whole leg's service in Jaeger for any span that carries a caller value.

Records go to cases-4de629315c4/<leg>-baggage-{sent,observed}.jsonl. The virtual key is kept in the leg dir only."""

import asyncio
import base64
import json
import os
import sys
import time
import uuid

import httpx

MODE, LEG, PORT = sys.argv[1], sys.argv[2], int(sys.argv[3])
JQ = int(sys.argv[4]) if len(sys.argv) > 4 else 15812
RIG = "rig"
D = f"{RIG}/legs/{LEG}"
OUT = f"{RIG}/cases-4de629315c4"
BASE = f"http://127.0.0.1:{PORT}"
MASTER = open(f"{RIG}/master.key").read().strip()
SERVICE = f"qa-{LEG}"
CALLER_SPAN = "00f067aa0ba902b7"
CALLER_TEAM = "team-from-caller"
CALLER_USER = "user-from-caller"
CALLER_ALIAS = "alias-from-caller"
OWN_ALIAS = "qa-own-alias"


def team_and_key() -> dict:
    path = f"{D}/team_key.json"
    if os.path.exists(path):
        return json.load(open(path))
    h = {"Authorization": f"Bearer {MASTER}"}
    with httpx.Client(base_url=BASE, timeout=60, trust_env=False) as c:
        team = c.post("/team/new", headers=h, json={"team_alias": f"qa-real-team-{LEG}", "object_permission": {"mcp_servers": ["qa_math"]}, "allowed_passthrough_routes": ["/relay/forward"]})
        team.raise_for_status()
        team_id = team.json()["team_id"]
        key = c.post(
            "/key/generate",
            headers=h,
            json={"team_id": team_id, "key_alias": OWN_ALIAS, "object_permission": {"mcp_servers": ["qa_math"]}, "allowed_passthrough_routes": ["/relay/forward"]},
        )
        key.raise_for_status()
        out = {"team_id": team_id, "key": key.json()["key"]}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(out, f)
    return out


def fresh() -> dict:
    sess = f"sess-{uuid.uuid4()}"
    tenant = f"acme{uuid.uuid4().hex[:8]}"
    trace = uuid.uuid4().hex
    end_user = f"end-user-{uuid.uuid4()}"
    bag = (
        f"litellm.team.id={CALLER_TEAM},user.id={CALLER_USER},session.id={sess},"
        f"litellm.metadata.user_api_key_alias={CALLER_ALIAS},qa.tenant={tenant}"
    )
    return {"session": sess, "tenant": tenant, "caller_trace": trace, "end_user": end_user, "baggage": bag}


def mark() -> str:
    return "qa" + uuid.uuid4().hex[:12]


def summarize(resp: httpx.Response) -> object:
    ctype = resp.headers.get("content-type", "")
    if "event-stream" in ctype:
        return {"events": resp.text.count("data:"), "done": "[DONE]" in resp.text or "message_stop" in resp.text or "response.completed" in resp.text}
    try:
        body = resp.json()
    except ValueError:
        return {"raw": resp.text[:200]}
    if isinstance(body, dict):
        out: dict = {"keys": sorted(body)[:12]}
        if "error" in body:
            out["error"] = str(body["error"])[:200]
        if "result" in body:
            out["result"] = str(body["result"])[:200]
        return out
    return {"type": type(body).__name__}


async def http_cell(client: httpx.AsyncClient, key: str, name: str) -> dict:
    f = fresh()
    m = mark()
    h = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "traceparent": f"00-{f['caller_trace']}-{CALLER_SPAN}-01",
        "baggage": f["baggage"],
    }
    prompt = f"Reply with one word. {m}"
    if name == "chat":
        path, body = "/v1/chat/completions", {"model": "live-nano", "max_tokens": 32, "user": f["end_user"], "messages": [{"role": "user", "content": prompt}]}
    elif name == "chat_stream":
        path, body = "/v1/chat/completions", {"model": "live-nano", "max_tokens": 32, "stream": True, "user": f["end_user"], "messages": [{"role": "user", "content": prompt}]}
    elif name == "messages":
        path, body = "/v1/messages", {"model": "live-nano", "max_tokens": 32, "messages": [{"role": "user", "content": prompt}]}
        h["x-litellm-customer-id"] = f["end_user"]
    elif name == "responses":
        path, body = "/v1/responses", {"model": "live-nano", "max_output_tokens": 16, "user": f["end_user"], "input": prompt}
    elif name == "relay_forward":
        path, body = "/relay/forward", {"model": "gpt-5.4-nano", "max_completion_tokens": 32, "user": f["end_user"], "messages": [{"role": "user", "content": prompt}]}
    elif name == "mcp_call":
        a = int(uuid.uuid4().int % 100000)
        path = "/mcp"
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "qa_math-add", "arguments": {"a": a, "b": 1}}}
        h["Accept"] = "application/json, text/event-stream"
        h["x-litellm-customer-id"] = f["end_user"]
        f["a"] = a
    else:
        raise ValueError(name)
    t0 = time.time()
    resp = await client.post(BASE + path, json=body, headers=h)
    return {
        "cell": name,
        "path": path,
        "status": resp.status_code,
        "traceresponse": resp.headers.get("traceresponse"),
        "call_id": resp.headers.get("x-litellm-call-id"),
        "sent_baggage": f["baggage"],
        "sent_traceparent": h["traceparent"],
        "sent_end_user": f["end_user"],
        "end_user_via": "header x-litellm-customer-id" if "x-litellm-customer-id" in h else "body user",
        "mark": m,
        "body": summarize(resp),
        "t0": t0,
        "t1": time.time(),
        **{k: v for k, v in f.items() if k in ("session", "tenant", "caller_trace", "end_user", "a")},
    }


async def ws_cell(key: str) -> dict:
    import websockets

    f = fresh()
    out = {"cell": "realtime_ws", "path": "/v1/realtime?model=live-nano", "sent_baggage": f["baggage"], "sent_end_user": f["end_user"], "end_user_via": "header x-litellm-customer-id", **{k: v for k, v in f.items() if k in ("session", "tenant", "caller_trace", "end_user")}}
    out["t0"] = time.time()
    try:
        async with websockets.connect(
            f"ws://127.0.0.1:{PORT}/v1/realtime?model=live-nano",
            additional_headers={
                "Authorization": f"Bearer {key}",
                "traceparent": f"00-{f['caller_trace']}-{CALLER_SPAN}-01",
                "baggage": f["baggage"],
                "x-litellm-customer-id": f["end_user"],
            },
            open_timeout=20,
        ) as ws:
            out["handshake"] = "accepted (101)"
            out["traceresponse"] = ws.response.headers.get("traceresponse") if ws.response else None
            out["call_id"] = ws.response.headers.get("x-litellm-call-id") if ws.response else None
            try:
                frame = await asyncio.wait_for(ws.recv(), timeout=20)
                out["first_frame"] = json.loads(frame).get("type") if isinstance(frame, str) else "binary"
            except websockets.ConnectionClosed as closed:
                out["closed"] = [closed.rcvd.code if closed.rcvd else None, (closed.rcvd.reason if closed.rcvd else "")[:120]]
            except asyncio.TimeoutError:
                out["first_frame"] = "timeout"
    except Exception as e:  # recorded, not hidden
        out["handshake"] = f"{type(e).__name__}: {str(e)[:160]}"
    out["t1"] = time.time()
    return out


CELLS = ["chat", "chat_stream", "messages", "responses", "relay_forward", "mcp_call"]


async def drive() -> None:
    tk = team_and_key()
    only = set(filter(None, os.environ.get("CELLS_ONLY", "").split(",")))
    rows = []
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        for name in CELLS:
            if only and name not in only:
                continue
            try:
                rows.append(await http_cell(client, tk["key"], name))
            except Exception as e:
                rows.append({"cell": name, "exception": f"{type(e).__name__}: {e}"})
            print(json.dumps({k: rows[-1].get(k) for k in ("cell", "status", "traceresponse", "body")})[:400], flush=True)
    if not only or "realtime_ws" in only:
        rows.append(await ws_cell(tk["key"]))
        print(json.dumps({k: rows[-1].get(k) for k in ("cell", "handshake", "traceresponse", "closed", "first_frame")}), flush=True)
    if only:
        kept = [json.loads(x) for x in open(f"{OUT}/{LEG}-baggage-sent.jsonl")]
        redone = {r["cell"] for r in rows}
        rows = [r for r in kept if r["cell"] not in redone] + rows
    with open(f"{OUT}/{LEG}-baggage-sent.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def tag(s: dict, k: str):
    return next((t["value"] for t in s.get("tags", []) if t["key"] == k), None)


def collect() -> None:
    tk = json.load(open(f"{D}/team_key.json"))
    own_team = tk["team_id"]
    jc = httpx.Client(base_url=f"http://127.0.0.1:{JQ}", timeout=30, trust_env=False)
    pc = httpx.Client(base_url=BASE, timeout=60, trust_env=False, headers={"Authorization": f"Bearer {MASTER}"})
    lf_pk = next(l.split("=", 1)[1].strip() for l in open(f"{RIG}/lf/.env") if l.startswith("LF_PK="))
    lf_sk = next(l.split("=", 1)[1].strip() for l in open(f"{RIG}/lf/.env") if l.startswith("LF_SK="))
    lf = httpx.Client(base_url="http://127.0.0.1:15890", timeout=30, trust_env=False, headers={"Authorization": "Basic " + base64.b64encode(f"{lf_pk}:{lf_sk}".encode()).decode()})
    mix = [json.loads(x) for x in open(f"{D}/mixpanel.jsonl")] if os.path.exists(f"{D}/mixpanel.jsonl") else []
    sent = [json.loads(x) for x in open(f"{OUT}/{LEG}-baggage-sent.jsonl")]

    def spans_of(trace_id: str | None) -> list[dict]:
        if not trace_id:
            return []
        r = jc.get(f"/api/traces/{trace_id}")
        if r.status_code != 200:
            return []
        out = []
        for t in r.json().get("data") or []:
            procs = t.get("processes", {})
            out += [s for s in t["spans"] if procs.get(s["processID"], {}).get("serviceName") == SERVICE]
        return out

    def classify(v, rec):
        if v is None:
            return None
        if v in (CALLER_TEAM, CALLER_USER, CALLER_ALIAS):
            return "CALLER"
        if v == own_team:
            return "own-team"
        if v == OWN_ALIAS:
            return "own-alias"
        if v == rec.get("end_user"):
            return "end-user"
        if v == rec.get("session"):
            return "caller-session"
        if isinstance(v, str) and rec.get("tenant") and rec["tenant"] in v:
            return "caller-tenant"
        return "other"

    observed = []
    for rec in sent:
        o = {k: rec.get(k) for k in ("cell", "path", "status", "handshake", "closed", "first_frame")}
        if "exception" in rec:
            o["exception"] = rec["exception"]
            observed.append(o)
            continue
        tr = (rec.get("traceresponse") or "").split("-")
        proxy_trace = tr[1] if len(tr) == 4 else None
        if proxy_trace is None and rec["cell"] == "realtime_ws":
            # the handshake has no traceresponse: find the WebSocket server span by time window and route
            r = jc.get("/api/traces", params={"service": SERVICE, "start": int(rec["t0"] * 1e6) - 2_000_000, "end": int(rec["t1"] * 1e6) + 2_000_000, "limit": 50})
            cands = [t for t in (r.json().get("data") or []) if any("realtime" in s["operationName"] for s in t["spans"])]
            proxy_trace = cands[0]["traceID"] if len(cands) == 1 else None
            o["ws_trace_found_by_window"] = len(cands)
        o["trace"] = None if proxy_trace is None else ("caller" if proxy_trace == rec.get("caller_trace") else "new")
        spans = spans_of(proxy_trace)
        by_id = {s["spanID"]: s for s in spans}
        rows = []
        for s in sorted(spans, key=lambda s: s["startTime"]):
            refs = [r for r in s.get("references", []) if r["refType"] == "CHILD_OF"]
            parent = "ROOT" if not refs else (by_id[refs[0]["spanID"]]["operationName"] if refs[0]["spanID"] in by_id else ("CALLER" if refs[0]["spanID"] == CALLER_SPAN else "EXTERNAL"))
            ident = {
                "team": classify(tag(s, "litellm.team.id"), rec),
                "user.id": classify(tag(s, "user.id"), rec),
                "alias": classify(tag(s, "litellm.metadata.user_api_key_alias"), rec),
            }
            caller_valued = sorted(t["key"] for t in s.get("tags", []) if isinstance(t.get("value"), str) and (any(c in t["value"] for c in (CALLER_TEAM, CALLER_USER, CALLER_ALIAS)) or (rec.get("tenant") and rec["tenant"] in t["value"]) or (rec.get("session") and rec["session"] in t["value"])))
            rows.append({"span": s["operationName"], "kind": tag(s, "span.kind"), "parent": parent, **{k: v for k, v in ident.items() if v}, "attrs_holding_caller_values": caller_valued})
        o["spans"] = rows
        o["spans_under_caller_trace"] = len(spans_of(rec.get("caller_trace"))) if proxy_trace != rec.get("caller_trace") else len(spans)
        o["caller_team_spans"] = sorted({r["span"] for r in rows if r.get("team") == "CALLER"})
        o["own_team_spans"] = sorted({r["span"] for r in rows if r.get("team") == "own-team"})
        o["caller_user_spans"] = sorted({r["span"] for r in rows if r.get("user.id") == "CALLER"})
        o["caller_alias_spans"] = sorted({r["span"] for r in rows if r.get("alias") == "CALLER"})
        mrows = [m for m in mix if (proxy_trace and m.get("trace") == proxy_trace) or (rec.get("call_id") and m["attrs"].get("litellm.call_id") == rec.get("call_id"))]
        o["mixpanel_user_id"] = sorted({str(classify(m["attrs"].get("user.id"), rec)) for m in mrows})
        o["mixpanel_spans"] = len(mrows)
        if rec.get("call_id") and rec["cell"] != "realtime_ws":
            row = None
            for _ in range(12):
                r = pc.get("/spend/logs", params={"request_id": rec["call_id"]})
                data = r.json() if r.status_code == 200 else []
                data = data if isinstance(data, list) else data.get("data", []) if isinstance(data, dict) else []
                if data:
                    row = data[0]
                    break
                time.sleep(5)
            if row is None:
                o["spend_log"] = "no row"
            else:
                tags = row.get("request_tags") or []
                o["spend_log"] = {
                    "session_id": "caller-session" if row.get("session_id") == rec.get("session") else ("caller-trace" if row.get("session_id") == rec.get("caller_trace") else ("proxy-trace" if row.get("session_id") == proxy_trace else ("none" if not row.get("session_id") else "other"))),
                    "tenant_tag": f"tenant:{rec['tenant']}" in tags,
                    "end_user": "end-user" if row.get("end_user") == rec.get("end_user") else ("CALLER" if row.get("end_user") == CALLER_USER else (row.get("end_user") or "none")),
                    "team_id": "own-team" if row.get("team_id") == own_team else ("CALLER" if row.get("team_id") == CALLER_TEAM else row.get("team_id")),
                    "user": "CALLER" if row.get("user") == CALLER_USER else ("empty" if not row.get("user") else "other"),
                }
        if proxy_trace and rec["cell"] in ("chat", "chat_stream", "messages", "responses"):
            lf_trace = None
            for _ in range(18):
                r = lf.get(f"/api/public/traces/{proxy_trace}")
                if r.status_code == 200:
                    lf_trace = r.json()
                    if lf_trace.get("sessionId"):
                        break
                time.sleep(5)
            o["langfuse"] = None if lf_trace is None else {
                "sessionId": "caller-session" if lf_trace.get("sessionId") == rec.get("session") else lf_trace.get("sessionId"),
                "userId": "end-user" if lf_trace.get("userId") == rec.get("end_user") else ("CALLER" if lf_trace.get("userId") == CALLER_USER else lf_trace.get("userId")),
            }
        observed.append(o)
        print(json.dumps({k: o.get(k) for k in ("cell", "status", "trace", "caller_team_spans", "own_team_spans", "caller_user_spans", "mixpanel_user_id", "spend_log", "langfuse")}), flush=True)

    # service-wide: does any span this leg exported carry a caller value at all?
    sweep = {}
    for k, v in (("litellm.team.id", CALLER_TEAM), ("user.id", CALLER_USER), ("litellm.metadata.user_api_key_alias", CALLER_ALIAS)):
        r = jc.get("/api/traces", params={"service": SERVICE, "tags": json.dumps({k: v}), "lookback": "6h", "limit": 2000})
        traces = r.json().get("data") or []
        sweep[f"{k}={v}"] = {"traces": len(traces), "spans": sum(1 for t in traces for s in t["spans"] if tag(s, k) == v)}
    observed.append({"cell": "_service_sweep", "sweep": sweep})
    print(json.dumps(sweep), flush=True)
    with open(f"{OUT}/{LEG}-baggage-observed.jsonl", "w") as fh:
        for r in observed:
            fh.write(json.dumps(r) + "\n")


if MODE == "drive":
    asyncio.run(drive())
else:
    collect()
