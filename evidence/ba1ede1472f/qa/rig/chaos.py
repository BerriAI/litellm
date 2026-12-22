"""Chaos under steady traffic against one proxy: a worker SIGKILL, a tracing-backend pause, and an upstream outage.

usage: chaos.py <label> <port> <tree> <pid file>
Timeline (seconds from start, 90 s of traffic at concurrency 8, every request with a fresh caller traceparent,
tracestate and baggage, round robin over GET /v1/models, chat, and /relay/forward):
  15  SIGKILL one uvicorn worker of the proxy
  35  docker pause qa87-jaeger (the OTLP endpoint)        50  docker unpause
  60  upstream recorder answers 503 (OpenAI and relays)    72  upstream back
Per phase: statuses, and among 200s how many traceresponses name a new trace vs the caller's.
After the run: the upstream recorder's view of the /relay/forward requests, and Jaeger for requests sent after recovery.
"""
import asyncio
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

label, port, tree, pidfile = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
R = Path(os.path.expanduser("~/rig-qa87"))
VKEY = (R / "keys" / f"{tree}.vkey").read_text().strip()
P = f"http://127.0.0.1:{port}"
DOWN = R / "recorder.down"
ROUTES = ("models", "chat", "relay")
PHASES = ((0, 15, "steady"), (15, 35, "worker killed at 15s"), (35, 50, "tracing backend paused"), (50, 60, "tracing back"),
          (60, 72, "upstream 503"), (72, 90, "upstream back"))
results = []
events = []
T0 = 0.0


async def one(client, i):
    route = ROUTES[i % 3]
    mark = "qa-" + secrets.token_hex(6)
    ct = secrets.token_hex(16)
    h = {"Authorization": f"Bearer {VKEY}", "traceparent": f"00-{ct}-00f067aa0ba902b7-01", "tracestate": "vendor=caller",
         "baggage": f"user.id=user-from-caller,session.id=sess-{mark}"}
    t = time.time() - T0
    try:
        if route == "models":
            r = await client.get(P + "/v1/models", headers=h)
        elif route == "chat":
            r = await client.post(P + "/v1/chat/completions", headers=h, json={"model": "gpt-nano", "max_tokens": 16,
                                  "messages": [{"role": "user", "content": f"Say ok. {mark}"}]})
        else:
            r = await client.post(P + "/relay/forward", headers=h, json={"model": "gpt-5.4-nano", "max_completion_tokens": 16,
                                  "messages": [{"role": "user", "content": f"Say ok. {mark}"}]})
        status, tr = r.status_code, r.headers.get("traceresponse")
    except Exception as e:  # noqa: BLE001
        status, tr = type(e).__name__, None
    results.append({"t": round(t, 2), "route": route, "status": status, "tr": tr, "ct": ct, "mark": mark})


async def traffic():
    async with httpx.AsyncClient(timeout=60) as client:
        i = 0

        async def worker(w):
            nonlocal i
            while time.time() - T0 < 90:
                i += 1
                await one(client, i)

        await asyncio.gather(*(worker(w) for w in range(8)))


async def faults():
    sup = int(Path(pidfile).read_text().strip())
    await asyncio.sleep(15)
    kids = [int(x) for x in subprocess.run(["pgrep", "-P", str(sup)], capture_output=True, text=True).stdout.split()]
    workers = [k for k in kids if b"spawn_main" in Path(f"/proc/{k}/cmdline").read_bytes()]
    if workers:
        os.kill(workers[0], signal.SIGKILL)
    events.append({"t": round(time.time() - T0, 1), "event": f"SIGKILL worker {workers[0] if workers else None} of {len(workers)}"})
    await asyncio.sleep(20)
    subprocess.run(["docker", "pause", "qa87-jaeger"], capture_output=True)
    events.append({"t": round(time.time() - T0, 1), "event": "docker pause qa87-jaeger"})
    await asyncio.sleep(15)
    subprocess.run(["docker", "unpause", "qa87-jaeger"], capture_output=True)
    events.append({"t": round(time.time() - T0, 1), "event": "docker unpause qa87-jaeger"})
    await asyncio.sleep(10)
    DOWN.touch()
    events.append({"t": round(time.time() - T0, 1), "event": "upstream answers 503"})
    await asyncio.sleep(12)
    DOWN.unlink(missing_ok=True)
    events.append({"t": round(time.time() - T0, 1), "event": "upstream back"})
    kids2 = [int(x) for x in subprocess.run(["pgrep", "-P", str(sup)], capture_output=True, text=True).stdout.split()]
    events.append({"t": round(time.time() - T0, 1), "event": f"workers alive now: {len([k for k in kids2 if b'spawn_main' in Path(f'/proc/{k}/cmdline').read_bytes()])}"})


async def main():
    global T0
    T0 = time.time()
    await asyncio.gather(traffic(), faults())


asyncio.run(main())
DOWN.unlink(missing_ok=True)
time.sleep(25)
out = {"label": label, "events": events, "phases": {}}
for a, b, name in PHASES:
    rs = [r for r in results if a <= r["t"] < b]
    ok = [r for r in rs if r["status"] == 200]
    out["phases"][f"{a}-{b}s {name}"] = {
        "requests": len(rs), "statuses": dict(Counter(f"{r['route']}:{r['status']}" for r in rs)),
        "200s naming": dict(Counter("caller trace" if r["tr"] and r["tr"].split("-")[1] == r["ct"] else ("new trace" if r["tr"] else "no traceresponse") for r in ok)),
    }
ups = {}
for l in (R / "logs" / "upstream.jsonl").read_text().splitlines():
    u = json.loads(l)
    if u.get("mark"):
        ups[u["mark"]] = u
relay_ok = [r for r in results if r["route"] == "relay" and r["status"] == 200]
out["relay_upstream"] = dict(Counter(
    ("caller traceparent" if (ups.get(r["mark"], {}).get("traceparent") or [""])[0].split("-")[1:2] == [r["ct"]] else "proxy traceparent")
    + ("+caller baggage" if any("user-from-caller" in b for b in ups.get(r["mark"], {}).get("baggage", [])) else ", no caller baggage")
    for r in relay_ok if r["mark"] in ups))
c = httpx.Client(timeout=30)
late = [r for r in results if r["t"] >= 75 and r["status"] == 200 and r["tr"]][:20]
roots = Counter()
for r in late:
    tid, sid = r["tr"].split("-")[1:3]
    d = c.get(f"http://127.0.0.1:24121/api/traces/{tid}").json().get("data") or []
    srv = [s for t in d for s in t["spans"] if s["spanID"] == sid]
    roots["root span in Jaeger" if srv and not srv[0].get("references") else ("child span" if srv else "not in Jaeger")] += 1
    d2 = c.get(f"http://127.0.0.1:24121/api/traces/{r['ct']}").json().get("data") or []
    roots["caller trace has spans"] += 1 if d2 else 0
out["after_recovery_jaeger_sample"] = dict(roots)
(R / "out" / f"chaos-{label}.json").write_text(json.dumps(out, indent=1))
(R / "out" / f"chaos-{label}-raw.jsonl").write_text("\n".join(json.dumps(r) for r in results))
print(json.dumps(out))
