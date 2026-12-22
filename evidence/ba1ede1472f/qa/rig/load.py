"""Steady load / spike against one proxy, every request carrying a fresh caller traceparent, tracestate and baggage.

usage: load.py <label> <port> <tree> <seconds> <concurrency> [mode: steady|spike] [svc leg]
Mix per request (round robin): GET /v1/models, POST /v1/chat/completions (real OpenAI), POST /relay/forward,
POST /relay/preserve. Afterwards checks the upstream recorder for every relay request and Jaeger for a sample of
caller trace ids. Writes ~/rig-qa87/out/load-<label>.json.
"""
import asyncio
import json
import os
import random
import secrets
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx

label, port, tree, seconds, conc = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
mode = sys.argv[6] if len(sys.argv) > 6 else "steady"
svc = "qa87-" + (sys.argv[7] if len(sys.argv) > 7 else label)
R = Path(os.path.expanduser("~/rig-qa87"))
VKEY = (R / "keys" / f"{tree}.vkey").read_text().strip()
P = f"http://127.0.0.1:{port}"
ROUTES = ["models", "chat", "relay_forward", "relay_preserve"]
results = []


def headers(mark, ct):
    return {"Authorization": f"Bearer {VKEY}", "traceparent": f"00-{ct}-00f067aa0ba902b7-01", "tracestate": "vendor=caller",
            "baggage": f"litellm.team.id=team-from-caller,user.id=user-from-caller,session.id=sess-{mark}"}


async def one(client, route):
    mark = "qa-" + secrets.token_hex(6)
    ct = secrets.token_hex(16)
    h = headers(mark, ct)
    t0 = time.perf_counter()
    try:
        if route == "models":
            r = await client.get(P + "/v1/models", headers=h)
        elif route == "chat":
            r = await client.post(P + "/v1/chat/completions", headers=h, json={"model": "gpt-nano", "max_tokens": 16,
                                  "messages": [{"role": "user", "content": f"Say ok. {mark}"}]})
        else:
            path = "/relay/forward" if route == "relay_forward" else "/relay/preserve"
            r = await client.post(P + path, headers=h, json={"model": "gpt-5.4-nano", "max_completion_tokens": 16,
                                  "messages": [{"role": "user", "content": f"Say ok. {mark}"}]})
        status, tr = r.status_code, r.headers.get("traceresponse")
    except Exception as e:  # noqa: BLE001
        status, tr = type(e).__name__, None
    results.append({"route": route, "status": status, "ms": (time.perf_counter() - t0) * 1000, "mark": mark, "ct": ct, "tr": tr,
                    "t": time.time()})


async def steady():
    deadline = time.time() + seconds
    i = 0
    async with httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=conc * 2)) as client:
        async def worker(w):
            nonlocal i
            while time.time() < deadline:
                route = ROUTES[i % len(ROUTES)]
                i += 1
                await one(client, route)
        await asyncio.gather(*(worker(w) for w in range(conc)))


async def spike():
    async with httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=conc * 2)) as client:
        await asyncio.gather(*(one(client, ROUTES[i % len(ROUTES)]) for i in range(conc)))


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))], 1) if xs else None


def main():
    t0 = time.time()
    asyncio.run(steady() if mode == "steady" else spike())
    wall = time.time() - t0
    time.sleep(20)
    ups = defaultdict(list)
    for l in (R / "logs" / "upstream.jsonl").read_text().splitlines():
        u = json.loads(l)
        if u.get("mark") and u.get("ts", 0) >= t0 - 5:
            ups[u["mark"]].append(u)
    summary = {"label": label, "mode": mode, "seconds": round(wall, 1), "concurrency": conc, "total": len(results),
               "rps": round(len(results) / wall, 1), "routes": {}}
    for route in ROUTES:
        rs = [r for r in results if r["route"] == route]
        ok = [r for r in rs if r["status"] == 200]
        summary["routes"][route] = {"n": len(rs), "ok": len(ok), "statuses": dict(Counter(str(r["status"]) for r in rs)),
                                    "p50_ms": pct([r["ms"] for r in ok], 0.5), "p99_ms": pct([r["ms"] for r in ok], 0.99)}
    for route in ("relay_forward", "relay_preserve"):
        rs = [r for r in results if r["route"] == route and r["status"] == 200]
        kinds = Counter()
        for r in rs:
            u = ups.get(r["mark"])
            if not u:
                kinds["no upstream record"] += 1
                continue
            tp = u[0]["traceparent"][0] if u[0]["traceparent"] else None
            exact = f"00-{r['ct']}-00f067aa0ba902b7-01"
            k = ("caller exact" if tp == exact else "caller trace" if tp and tp.split("-")[1] == r["ct"] else
                 "proxy trace (=traceresponse)" if tp and r["tr"] and tp == r["tr"] else
                 "proxy trace" if tp and r["tr"] and tp.split("-")[1] == r["tr"].split("-")[1] else "OTHER trace" if tp else "none")
            kinds[f"tp {k}; baggage {'caller' if any('user-from-caller' in b for b in u[0]['baggage']) else 'none'}; tracestate {','.join(u[0]['tracestate']) or 'none'}"] += 1
        summary["routes"][route]["upstream"] = dict(kinds)
    sample = random.sample([r for r in results if r["status"] == 200], min(40, len([r for r in results if r["status"] == 200])))
    c = httpx.Client(timeout=60)
    in_caller = 0
    roots = Counter()
    for r in sample:
        d = c.get(f"http://127.0.0.1:24121/api/traces/{r['ct']}").json().get("data") or []
        in_caller += sum(1 for t in d for s in t["spans"] if t["processes"][s["processID"]]["serviceName"] == svc)
        if r["tr"]:
            tid, sid = r["tr"].split("-")[1:3]
            d2 = c.get(f"http://127.0.0.1:24121/api/traces/{tid}").json().get("data") or []
            srv = [s for t in d2 for s in t["spans"] if s["spanID"] == sid]
            roots["root" if srv and not srv[0].get("references") else ("child of caller" if srv else "not found")] += 1
    summary["jaeger_sample"] = {"n": len(sample), "spans_in_caller_traces": in_caller, "server_span_of_traceresponse": dict(roots)}
    out = R / "out" / f"load-{label}.json"
    out.write_text(json.dumps(summary, indent=1))
    (R / "out" / f"load-{label}-raw.jsonl").write_text("\n".join(json.dumps(r) for r in results))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
