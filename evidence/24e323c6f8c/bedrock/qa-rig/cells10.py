"""cells10.py <leg> <proxy port> <phase main|ft>: the Bedrock cells, sent as the master key against real Bedrock (us-west-2),
then collected from Jaeger, the spend log, the Mixpanel OTLP sink and the recording HTTPS proxy. Runs on the VM.

Every cell sends a fresh caller context: traceparent 00-<random trace>-00f067aa0ba902b7-01, tracestate vendor=caller,
baggage session.id=sess-<uuid>,user.id=user-from-caller, plus an end user end-user-<uuid>.

main phase:
  chat         POST /v1/chat/completions  model bedrock-haiku (bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0),
               end user as the body's `user`
  messages     POST /v1/messages          same deployment, Anthropic format, end user as litellm_metadata.user
  converse_pt  POST /bedrock/model/us.anthropic.claude-haiku-4-5-20251001-v1:0/converse  (Bedrock pass-through, through
               the deployment named with that model ID; the body is Bedrock's Converse schema, so the end user goes in
               the x-litellm-customer-id header)
  agent_rt     POST /bedrock/agents/AAAAAAAAAA/agentAliases/TSTALIASID/sessions/<mark>/text {"inputText": "hi"}
               (agent runtime relay; AWS answers 404 for the made-up agent; end user in x-litellm-customer-id)
ft phase (litellm_settings.forward_traceparent_to_llm_provider: true):
  chat_ft      the chat cell again

Writes $RIG/cases/<phase>-<leg>-{sent,observed}.jsonl. Records hold header values only for traceparent, tracestate
and baggage, never any credential."""

import asyncio
import json
import os
import sys
import time
import uuid

import httpx

LEG, PORT, PHASE = sys.argv[1], int(sys.argv[2]), sys.argv[3]
RIG = os.path.expanduser("~/rigs/lit11969-qa10")
D = f"{RIG}/legs/{PHASE}/{LEG}"
OUT = f"{RIG}/cases"
BASE = f"http://127.0.0.1:{PORT}"
MASTER = os.environ["QA_MASTER"]
JQ = "http://127.0.0.1:17582"
SERVICE = f"qa10-{LEG}"
MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
CALLER_SPAN = "00f067aa0ba902b7"
CALLER_USER = "user-from-caller"
CELLS = {"main": ["chat", "messages", "converse_pt", "agent_rt"], "ft": ["chat_ft"]}[PHASE]
GEN_AI_TAGS = ("gen_ai.request.model", "gen_ai.system", "gen_ai.provider.name", "gen_ai.operation.name")


def fresh() -> dict:
    trace = uuid.uuid4().hex
    sess = f"sess-{uuid.uuid4()}"
    return {
        "mark": "qa" + uuid.uuid4().hex[:12],
        "caller_trace": trace,
        "sent_tp": f"00-{trace}-{CALLER_SPAN}-01",
        "sent_ts": "vendor=caller",
        "session": sess,
        "sent_baggage": f"session.id={sess},user.id={CALLER_USER}",
        "end_user": f"end-user-{uuid.uuid4()}",
    }


async def send(client: httpx.AsyncClient, cell: str) -> dict:
    rec: dict = {"cell": cell, "phase": PHASE, **fresh()}
    h = {"Authorization": f"Bearer {MASTER}", "Content-Type": "application/json", "traceparent": rec["sent_tp"], "tracestate": rec["sent_ts"], "baggage": rec["sent_baggage"]}
    prompt = f"Reply with one word. {rec['mark']}"
    if cell in ("chat", "chat_ft"):
        rec["path"], rec["end_user_via"] = "/v1/chat/completions", "body user"
        body = {"model": "bedrock-haiku", "max_tokens": 16, "user": rec["end_user"], "messages": [{"role": "user", "content": prompt}]}
    elif cell == "messages":
        rec["path"], rec["end_user_via"] = "/v1/messages", "body litellm_metadata.user"
        body = {"model": "bedrock-haiku", "max_tokens": 16, "litellm_metadata": {"user": rec["end_user"]}, "messages": [{"role": "user", "content": prompt}]}
        h["anthropic-version"] = "2023-06-01"
    elif cell == "converse_pt":
        rec["path"], rec["end_user_via"] = f"/bedrock/model/{MODEL_ID}/converse", "header x-litellm-customer-id"
        body = {"messages": [{"role": "user", "content": [{"text": prompt}]}], "inferenceConfig": {"maxTokens": 16}}
        h["x-litellm-customer-id"] = rec["end_user"]
    elif cell == "agent_rt":
        rec["path"], rec["end_user_via"] = f"/bedrock/agents/AAAAAAAAAA/agentAliases/TSTALIASID/sessions/{rec['mark']}/text", "header x-litellm-customer-id"
        body = {"inputText": "hi"}
        h["x-litellm-customer-id"] = rec["end_user"]
    else:
        raise ValueError(cell)
    rec["t0"] = time.time()
    resp = await client.post(BASE + rec["path"], json=body, headers=h)
    rec["t1"] = time.time()
    rec["status"] = resp.status_code
    rec["traceresponse"] = resp.headers.get("traceresponse")
    rec["call_id"] = resp.headers.get("x-litellm-call-id")
    rec["reply_head"] = resp.text[:200]
    return rec


def trace_of(tp: str | None) -> str | None:
    return tp.split("-")[1] if tp and tp.count("-") == 3 else None


def tp_kind(v: str, rec: dict) -> str:
    if v == rec["sent_tp"]:
        return "caller verbatim"
    if trace_of(v) == rec["caller_trace"]:
        return "caller trace, new span"
    if rec.get("traceresponse") and v == rec["traceresponse"]:
        return "proxy trace (= traceresponse)"
    if rec.get("traceresponse") and trace_of(v) == trace_of(rec["traceresponse"]):
        return "proxy trace, other span"
    return "other"


def tag(s: dict, k: str):
    return next((t["value"] for t in s.get("tags", []) if t["key"] == k), None)


def jaeger_spans(jc: httpx.Client, trace_id: str | None) -> list:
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


def collect(rec: dict, jc: httpx.Client, pc: httpx.Client) -> dict:
    o = {k: rec.get(k) for k in ("cell", "phase", "path", "status", "traceresponse", "end_user_via", "reply_head")}
    o["call_id_header"] = rec.get("call_id") is not None
    proxy_trace = trace_of(rec.get("traceresponse"))
    o["server_trace"] = None if proxy_trace is None else ("caller trace" if proxy_trace == rec["caller_trace"] else "new trace")
    spans: list = []
    for _ in range(10):
        spans = jaeger_spans(jc, proxy_trace)
        if any(tag(s, "span.kind") == "server" for s in spans) and any(any(tag(s, k) for k in GEN_AI_TAGS) for s in spans):
            break
        time.sleep(3)
    ids = {s["spanID"] for s in spans}
    rows = []
    for s in sorted(spans, key=lambda s: s["startTime"]):
        refs = [r for r in s.get("references", []) if r["refType"] == "CHILD_OF"]
        parent = "ROOT" if not refs else ("in trace" if refs[0]["spanID"] in ids else ("CALLER span" if refs[0]["spanID"] == CALLER_SPAN else f"outside ({refs[0]['spanID']})"))
        gen = {k: tag(s, k) for k in GEN_AI_TAGS if tag(s, k)}
        rows.append({"span": s["operationName"], "span_id": s["spanID"], "kind": tag(s, "span.kind"), "parent": parent, **({"gen_ai": gen} if gen else {})})
    o["spans"] = rows
    server = [r for r in rows if r["kind"] == "server"]
    o["server_span"] = [{"span": r["span"], "parent": r["parent"]} for r in server]
    model = [r for r in rows if "bedrock" in str(r.get("gen_ai", {}).get("gen_ai.provider.name", "")) + str(r.get("gen_ai", {}).get("gen_ai.system", ""))]
    o["model_spans"] = [r["span"] for r in model]
    o["model_span_in_server_trace"] = bool(server) and bool(model)
    o["service_spans_in_caller_trace"] = len(jaeger_spans(jc, rec["caller_trace"])) if proxy_trace != rec["caller_trace"] else len(spans)
    mix = [json.loads(x) for x in open(f"{D}/mixpanel.jsonl")] if os.path.exists(f"{D}/mixpanel.jsonl") else []
    mrows = [m for m in mix if (proxy_trace and m.get("trace") == proxy_trace) or (rec.get("call_id") and m["attrs"].get("litellm.call_id") == rec["call_id"])]

    def who(v):
        if v is None:
            return "none"
        return "end-user" if v == rec["end_user"] else ("CALLER baggage user.id" if v == CALLER_USER else "other")

    o["mixpanel_user_id"] = sorted({who(m["attrs"].get("user.id")) for m in mrows if "user.id" in m["attrs"]}) or (["no user.id on any span"] if mrows else ["no Mixpanel span"])
    o["mixpanel_spans"] = len(mrows)
    if rec.get("call_id"):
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
            sid = row.get("session_id")
            o["spend_log"] = {
                "session_id": "caller baggage session.id" if sid == rec["session"] else ("caller trace ID" if sid == rec["caller_trace"] else ("proxy trace ID" if sid == proxy_trace else ("the call ID" if sid == rec.get("call_id") else ("none" if not sid else "other")))),
                "end_user": "end-user" if row.get("end_user") == rec["end_user"] else ("CALLER baggage user.id" if row.get("end_user") == CALLER_USER else (row.get("end_user") and "other" or "none")),
            }
    else:
        o["spend_log"] = "no x-litellm-call-id"
    wire = [json.loads(x) for x in open(f"{D}/wire.jsonl")] if os.path.exists(f"{D}/wire.jsonl") else []
    hits = [w for w in wire if rec["mark"] in (w.get("marks") or []) or rec["mark"] in w.get("path", "")]
    o["upstream"] = [{"host": w["host"], "path": w["path"], "status": w["status"], "error": w.get("error")} for w in hits]
    o["raw_traceparent"] = [w["traceparent"] for w in hits]
    o["raw_tracestate"] = [w["tracestate"] for w in hits]
    o["raw_baggage"] = [w["baggage"] for w in hits]
    o["upstream_tp"] = [[tp_kind(v, rec) for v in w["traceparent"]] or ["none"] for w in hits]
    o["upstream_ts"] = [["caller" if v == rec["sent_ts"] else "other" for v in w["tracestate"]] or ["none"] for w in hits]
    o["upstream_bag"] = [["caller" if v == rec["sent_baggage"] else "other" for v in w["baggage"]] or ["none"] for w in hits]
    o["sent"] = {k: rec[k] for k in ("sent_tp", "sent_ts", "sent_baggage", "session", "end_user", "mark")}
    return o


async def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        for cell in CELLS:
            try:
                rows.append(await send(client, cell))
            except Exception as e:
                rows.append({"cell": cell, "phase": PHASE, "exception": f"{type(e).__name__}: {e}"})
            print(json.dumps({k: rows[-1].get(k) for k in ("cell", "status", "exception")}), flush=True)
    with open(f"{OUT}/{PHASE}-{LEG}-sent.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "reply_head"}) + "\n")
    time.sleep(12)
    jc = httpx.Client(base_url=JQ, timeout=30, trust_env=False)
    pc = httpx.Client(base_url=BASE, timeout=60, trust_env=False, headers={"Authorization": f"Bearer {MASTER}"})
    with open(f"{OUT}/{PHASE}-{LEG}-observed.jsonl", "w") as fh:
        for r in rows:
            o = collect(r, jc, pc) if "exception" not in r else r
            fh.write(json.dumps(o) + "\n")
            print(json.dumps({k: o.get(k) for k in ("cell", "status", "server_trace", "server_span", "model_span_in_server_trace", "spend_log", "mixpanel_user_id", "upstream_tp", "upstream_ts", "upstream_bag")}), flush=True)


asyncio.run(main())
