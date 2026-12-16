"""burst9.py <leg> <proxy port> <n>: n concurrent POST /plugin-proxy/qa-plugin/echo calls as the master key. Two in three
send their own random caller traceparent, tracestate vendor=caller and a baggage carrying the body's mark; one in three
send the same tracestate and baggage but no traceparent. Per request, the traceparent the plugin backend (the recorder)
saw is compared with that request's own response traceresponse, so a trace context crossing between concurrent
requests shows up as "other". Runs on the VM. Writes $RIG/cases/<leg>-burst$BURST_TAG.json."""

import asyncio
import json
import os
import sys
import time
import uuid

import httpx

LEG, PORT, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
RIG = os.path.expanduser("~/rigs/lit11969-qa9")
MASTER = os.environ["QA_MASTER"]
PATH = "/plugin-proxy/qa-plugin/echo"


async def one(c: httpx.AsyncClient, i: int) -> dict:
    m = "qa" + uuid.uuid4().hex[:12]
    with_tp = i % 3 != 2
    trace = uuid.uuid4().hex
    tp = f"00-{trace}-00f067aa0ba902b7-01" if with_tp else None
    bag = f"user.id=user-from-caller,qa.cell={m}"
    h = {"Authorization": f"Bearer {MASTER}", "Content-Type": "application/json", "tracestate": "vendor=caller", "baggage": bag}
    if tp:
        h["traceparent"] = tp
    t = time.time()
    try:
        r = await c.post(f"http://127.0.0.1:{PORT}{PATH}", json={"note": f"burst {m}"}, headers=h)
        status, tr = r.status_code, r.headers.get("traceresponse")
    except Exception as e:
        status, tr = type(e).__name__, None
    return {"kind": "caller traceparent" if tp else "no caller traceparent", "status": status, "mark": m, "tp": tp, "trace": trace if tp else None, "bag": bag, "tr": tr, "s": round(time.time() - t, 3)}


def tp_kind(v: str, r: dict) -> str:
    trace = v.split("-")[1] if v.count("-") == 3 else ""
    if r["tp"] and v == r["tp"]:
        return "caller verbatim"
    if r["trace"] and trace == r["trace"]:
        return "caller trace, new span"
    if r["tr"] and v == r["tr"]:
        return "proxy trace (= own traceresponse)"
    if r["tr"] and trace == r["tr"].split("-")[1]:
        return "proxy trace, other span"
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
    out: dict = {"leg": LEG, "n": N, "wall_s": wall, "path": PATH, "kinds": {}}
    for r in res:
        s = out["kinds"].setdefault(r["kind"], {"sent": 0, "statuses": {}, "upstream_seen": 0, "traceresponse_present": 0, "traceparent": {}, "tracestate": {}, "baggage": {}, "upstream_traces": set(), "lat": []})
        s["sent"] += 1
        s["lat"].append(r["s"])
        s["statuses"][str(r["status"])] = s["statuses"].get(str(r["status"]), 0) + 1
        s["traceresponse_present"] += bool(r["tr"])
        for u in by_mark.get(r["mark"], []):
            s["upstream_seen"] += 1
            s["upstream_traces"].update(v.split("-")[1] for v in u["traceparent"] if v.count("-") == 3)
            for field, kinds in (
                ("traceparent", [tp_kind(v, r) for v in u["traceparent"]]),
                ("tracestate", ["caller" if v == "vendor=caller" else f"other({v})" for v in u["tracestate"]]),
                ("baggage", ["caller" if v == r["bag"] else f"other({v})" for v in u["baggage"]]),
            ):
                k = " + ".join(kinds) or "none"
                s[field][k] = s[field].get(k, 0) + 1
    for s in out["kinds"].values():
        lat = sorted(s.pop("lat"))
        s["latency_s"] = {"p50": lat[len(lat) // 2], "max": lat[-1]}
        s["distinct_upstream_traces"] = len(s.pop("upstream_traces"))
    with open(f"{RIG}/cases/{LEG}-burst{os.environ.get('BURST_TAG', '')}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out))


asyncio.run(main())
