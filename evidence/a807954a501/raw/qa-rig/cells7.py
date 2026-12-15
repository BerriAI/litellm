"""cells7.py <leg> <proxy port> : the a807954a501 round's relay cells, sent as the master key, then collected from the
upstream recorders. Runs on the VM.

Caller context unless the cell says EQ: traceparent Tc = 00-<random>-00f067aa0ba902b7-01, tracestate vendor=caller,
baggage B = session.id=..,user.id=user-from-caller,qa.cell=<mark>.
EQ cells: the caller sends exactly the configured T_EQ, S_EQ, B_EQ of /relay/eq and /relay/eq-plain.
/relay/difftp(-plain) configure T_D, S_D, B_D; /relay/difftp-nots configures only T_D.

relay_forward          /relay/forward (forward_headers: true)
relay_plain            /relay/plain   (no forward_headers)
relay_preserve         /relay/preserve (forward_headers + preserve_trace_context)
anthropic              /anthropic/v1/messages (dummy key -> upstream 401; only headers matter)
xptp_own_fwd           /relay/forward + x-pass-traceparent: Tc (the caller's own)
xptp_other_fwd         /relay/forward + x-pass-traceparent: Tx (another trace)
xptp_own_plain         /relay/plain   + x-pass-traceparent: Tc
xptp_other_plain       /relay/plain   + x-pass-traceparent: Tx
anthropic_xptp_other   /anthropic     + x-pass-traceparent: Tx
eq_fwd                 /relay/eq        caller sends T_EQ, S_EQ, B_EQ   <- headline
eq_plain               /relay/eq-plain  caller sends T_EQ, S_EQ, B_EQ   <- headline
difftp_fwd             /relay/difftp        caller Tc
difftp_plain           /relay/difftp-plain  caller Tc
difftp_nots_fwd        /relay/difftp-nots   caller Tc (route sets only a traceparent)
xpbag_fwd              /relay/forward + x-pass-baggage: X
mcp_xh                 MCP tools/call on qa_math_xh (extra_headers: ["traceparent", "baggage"])

Writes $RIG/cases/<leg>-{sent,observed}.jsonl."""

import asyncio
import json
import os
import sys
import time
import uuid

import httpx

LEG, PORT = sys.argv[1], int(sys.argv[2])
RIG = os.path.expanduser("~/rigs/lit11969-qa7")
D = f"{RIG}/legs/{LEG}"
OUT = f"{RIG}/cases"
BASE = f"http://127.0.0.1:{PORT}"
MASTER = os.environ["QA_MASTER"]
CALLER_SPAN = "00f067aa0ba902b7"
T_EQ = "00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01"
S_EQ = "vendor=caller"
B_EQ = "route.eq=qa-equal-baggage"
T_D = "00-d1ffd1ffd1ffd1ffd1ffd1ffd1ffd1ff-d1ffd1ffd1ffd1ff-01"
S_D = "route=cfg"
B_D = "route.cfg=qa-route-baggage"
CELLS = [
    "relay_forward", "relay_plain", "relay_preserve", "anthropic",
    "xptp_own_fwd", "xptp_other_fwd", "xptp_own_plain", "xptp_other_plain", "anthropic_xptp_other",
    "eq_fwd", "eq_plain", "difftp_fwd", "difftp_plain", "difftp_nots_fwd", "xpbag_fwd", "mcp_xh",
]
RELAY_PATH = {
    "relay_forward": "/relay/forward", "relay_plain": "/relay/plain", "relay_preserve": "/relay/preserve",
    "xptp_own_fwd": "/relay/forward", "xptp_other_fwd": "/relay/forward",
    "xptp_own_plain": "/relay/plain", "xptp_other_plain": "/relay/plain",
    "eq_fwd": "/relay/eq", "eq_plain": "/relay/eq-plain",
    "difftp_fwd": "/relay/difftp", "difftp_plain": "/relay/difftp-plain", "difftp_nots_fwd": "/relay/difftp-nots",
    "xpbag_fwd": "/relay/forward",
}


async def send(client: httpx.AsyncClient, name: str) -> dict:
    m = "qa" + uuid.uuid4().hex[:12]
    eq = name.startswith("eq_")
    caller_trace = T_EQ.split("-")[1] if eq else uuid.uuid4().hex
    tp = T_EQ if eq else f"00-{caller_trace}-{CALLER_SPAN}-01"
    bag = B_EQ if eq else f"session.id=sess-bag-{uuid.uuid4()},user.id=user-from-caller,qa.cell={m}"
    h = {
        "Authorization": f"Bearer {MASTER}",
        "Content-Type": "application/json",
        "traceparent": tp,
        "tracestate": S_EQ,
        "baggage": bag,
    }
    rec: dict = {"cell": name, "mark": m, "caller_trace": caller_trace, "sent_tp": tp, "sent_ts": S_EQ, "sent_baggage": bag}
    if name.startswith("xptp_own"):
        rec["xptp"] = h["x-pass-traceparent"] = tp
    elif "xptp_other" in name:
        rec["xptp"] = h["x-pass-traceparent"] = f"00-{uuid.uuid4().hex}-{uuid.uuid4().hex[:16]}-01"
    elif name == "xpbag_fwd":
        rec["xpbag"] = h["x-pass-baggage"] = f"xpass.k=x{m}"
    prompt = f"Reply with one word. {m}"
    raw = {"model": "gpt-5.4-nano", "max_completion_tokens": 16, "messages": [{"role": "user", "content": prompt}]}
    if name in RELAY_PATH:
        path, body = RELAY_PATH[name], raw
    elif name in ("anthropic", "anthropic_xptp_other"):
        path, body = "/anthropic/v1/messages", {"model": "claude-haiku-4-5", "max_tokens": 8, "messages": [{"role": "user", "content": prompt}]}
        h["anthropic-version"] = "2023-06-01"
    elif name == "mcp_xh":
        path = "/mcp"
        rec["a"] = int(uuid.uuid4().int % 100000)
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "qa_math_xh-add", "arguments": {"a": rec["a"], "b": 1}}}
        h["Accept"] = "application/json, text/event-stream"
    else:
        raise ValueError(name)
    rec["path"] = path
    rec["t0"] = time.time()
    resp = await client.post(BASE + path, json=body, headers=h)
    rec["t1"] = time.time()
    rec["status"] = resp.status_code
    rec["traceresponse"] = resp.headers.get("traceresponse")
    if name == "mcp_xh":
        rec["mcp_ok"] = f'"text":"{rec["a"] + 1}"' in resp.text.replace(" ", "")
    return rec


def tp_class(tp: str, rec: dict, proxy_trace) -> str:
    parts = tp.split("-")
    if len(parts) != 4:
        return f"other({tp[:60]})"
    trace = parts[1]
    if tp == rec["sent_tp"]:
        label = "configured=caller verbatim" if rec["sent_tp"] == T_EQ else "caller verbatim"
        return label + ("(=x-pass)" if rec.get("xptp") == tp else "")
    if tp == T_D:
        return "configured verbatim"
    if rec.get("xptp") and tp == rec["xptp"]:
        return "x-pass verbatim"
    if trace == rec["caller_trace"]:
        return "caller trace, new span"
    if proxy_trace and trace == proxy_trace:
        return "proxy trace"
    return f"other({tp[:60]})"


def ts_class(ts: str, rec: dict) -> str:
    if ts == S_EQ:
        return "configured=caller" if rec["sent_tp"] == T_EQ else "caller"
    if ts == S_D:
        return "configured"
    return f"other({ts[:60]})"


def bag_class(v: str, rec: dict) -> str:
    if v == rec["sent_baggage"]:
        return "configured=caller" if v == B_EQ else "CALLER"
    if f"qa.cell={rec['mark']}" in v:
        return "CALLER(partial)"
    if v == B_D:
        return "configured"
    if rec.get("xpbag") and v == rec["xpbag"]:
        return "x-pass"
    return f"other({v[:80]})"


def jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path) if x.strip()]


def collect(rec: dict) -> dict:
    o = {k: rec.get(k) for k in ("cell", "path", "status")}
    proxy_trace = rec["traceresponse"].split("-")[1] if rec.get("traceresponse") else None
    o["proxy_trace"] = None if not proxy_trace else ("caller" if proxy_trace == rec["caller_trace"] else "new")
    if rec["cell"] == "mcp_xh":
        o["mcp_ok"] = rec.get("mcp_ok")
        hits = [r for r in jsonl(f"{D}/mcp_xh.jsonl") if r.get("method") == "tools/call" and ((r.get("params") or {}).get("arguments") or {}).get("a") == rec["a"]]
        metas = [((r.get("params") or {}).get("_meta") or {}) for r in hits]
        o["meta_traceparent"] = [[tp_class(mm["traceparent"], rec, proxy_trace)] if mm.get("traceparent") else ["none"] for mm in metas]
        o["meta_baggage_has_caller"] = [rec["mark"] in (mm.get("baggage") or "") for mm in metas]
    else:
        hits = [r for r in jsonl(f"{D}/upstream.jsonl") if rec["mark"] in (r.get("marks") or [])]
        o["xpass_literal"] = [[len(r.get("x_pass_traceparent") or []), len(r.get("x_pass_baggage") or [])] for r in hits]
    o["upstream_requests"] = len(hits)
    o["traceparent"] = [[tp_class(v, rec, proxy_trace) for v in r["traceparent"]] or ["none"] for r in hits]
    o["tracestate"] = [[ts_class(v, rec) for v in r["tracestate"]] or ["none"] for r in hits]
    o["baggage"] = [[bag_class(v, rec) for v in r["baggage"]] or ["none"] for r in hits]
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
            print(json.dumps({k: rows[-1].get(k) for k in ("cell", "status", "exception")}), flush=True)
    with open(f"{OUT}/{LEG}-sent.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    time.sleep(5)
    with open(f"{OUT}/{LEG}-observed.jsonl", "w") as fh:
        for r in rows:
            o = collect(r) if "exception" not in r else r
            fh.write(json.dumps(o) + "\n")
            print(json.dumps(o)[:500], flush=True)


asyncio.run(main())
