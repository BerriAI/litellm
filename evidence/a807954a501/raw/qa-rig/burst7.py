"""burst7.py <leg> <proxy port> <n>: n concurrent calls split evenly over /relay/eq, /relay/eq-plain (the caller sends
exactly the configured traceparent, tracestate and baggage) and /relay/forward (the caller's own random trace and
baggage with its mark). Counts, per route, the trace context the upstream recorder saw. Runs on the VM.
Writes $RIG/cases/<leg>-burst$BURST_TAG.json."""

import asyncio
import json
import os
import sys
import time
import uuid

import httpx

LEG, PORT, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
RIG = os.path.expanduser("~/rigs/lit11969-qa7")
MASTER = os.environ["QA_MASTER"]
T_EQ = "00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01"
S_EQ = "vendor=caller"
B_EQ = "route.eq=qa-equal-baggage"
ROUTES = ["/relay/eq", "/relay/eq-plain", "/relay/forward"]


async def one(c: httpx.AsyncClient, i: int) -> dict:
    m = "qa" + uuid.uuid4().hex[:12]
    path = ROUTES[i % 3]
    if path == "/relay/forward":
        trace = uuid.uuid4().hex
        tp, bag = f"00-{trace}-00f067aa0ba902b7-01", f"session.id=sess-burst-{uuid.uuid4()},user.id=user-from-caller,qa.cell={m}"
    else:
        trace, tp, bag = T_EQ.split("-")[1], T_EQ, B_EQ
    h = {"Authorization": f"Bearer {MASTER}", "Content-Type": "application/json", "traceparent": tp, "tracestate": S_EQ, "baggage": bag}
    body = {"model": "gpt-5.4-nano", "max_completion_tokens": 16, "messages": [{"role": "user", "content": f"Say ok {m}"}]}
    t = time.time()
    try:
        r = await c.post(f"http://127.0.0.1:{PORT}{path}", json=body, headers=h)
        status, tr = r.status_code, r.headers.get("traceresponse")
    except Exception as e:
        status, tr = type(e).__name__, None
    return {"path": path, "status": status, "mark": m, "tp": tp, "trace": trace, "bag": bag, "tr": tr, "s": round(time.time() - t, 3)}


def tp_kind(v: str, r: dict) -> str:
    if v == r["tp"]:
        return "configured=caller verbatim" if r["tp"] == T_EQ else "caller verbatim"
    trace = v.split("-")[1] if v.count("-") == 3 else ""
    if trace == r["trace"]:
        return "caller trace, new span"
    if r["tr"] and trace == r["tr"].split("-")[1]:
        return "proxy trace"
    return "other"


async def main() -> None:
    t0 = time.time()
    async with httpx.AsyncClient(timeout=180, trust_env=False, limits=httpx.Limits(max_connections=N)) as c:
        res = await asyncio.gather(*(one(c, i) for i in range(N)))
    wall = round(time.time() - t0, 2)
    await asyncio.sleep(3)
    ups = [json.loads(x) for x in open(f"{RIG}/legs/{LEG}/upstream.jsonl") if x.strip()]
    by_mark: dict = {}
    for u in ups:
        for mk in u.get("marks") or []:
            by_mark.setdefault(mk, []).append(u)
    out: dict = {"leg": LEG, "n": N, "wall_s": wall, "routes": {}}
    for r in res:
        s = out["routes"].setdefault(r["path"], {"sent": 0, "statuses": {}, "upstream_seen": 0, "traceparent": {}, "tracestate": {}, "baggage": {}, "lat": []})
        s["sent"] += 1
        s["lat"].append(r["s"])
        s["statuses"][str(r["status"])] = s["statuses"].get(str(r["status"]), 0) + 1
        for u in by_mark.get(r["mark"], []):
            s["upstream_seen"] += 1
            k = " + ".join(tp_kind(v, r) for v in u["traceparent"]) or "none"
            s["traceparent"][k] = s["traceparent"].get(k, 0) + 1
            k = " + ".join(("configured=caller" if r["tp"] == T_EQ else "caller") if v == S_EQ else "other" for v in u["tracestate"]) or "none"
            s["tracestate"][k] = s["tracestate"].get(k, 0) + 1
            k = " + ".join(("configured=caller" if v == B_EQ else "caller") if v == r["bag"] else "other" for v in u["baggage"]) or "none"
            s["baggage"][k] = s["baggage"].get(k, 0) + 1
    for s in out["routes"].values():
        lat = sorted(s.pop("lat"))
        s["latency_s"] = {"p50": lat[len(lat) // 2], "max": lat[-1]}
    with open(f"{RIG}/cases/{LEG}-burst{os.environ.get('BURST_TAG', '')}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out))


asyncio.run(main())
