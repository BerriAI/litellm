"""Load, spike and chaos traffic for one leg, then a per-trace check of the server span in Jaeger.

usage: stress.py MODE LEG PORT[,PORT2] JAEGER_PORT OUT [--seconds S] [--rps R] [--burst N] [--chaos]
Each request carries its own cost_center and traceparent; the check reads every trace back from Jaeger.
"""
import argparse
import asyncio
import json
import os
import random
import secrets
import statistics
import subprocess
import time

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["load", "spike"])
ap.add_argument("leg")
ap.add_argument("ports")
ap.add_argument("jaeger", type=int)
ap.add_argument("out")
ap.add_argument("--seconds", type=float, default=120)
ap.add_argument("--rps", type=float, default=4)
ap.add_argument("--burst", type=int, default=80)
ap.add_argument("--chaos", action="store_true")
ap.add_argument("--key", default=os.environ.get("VK", ""))
a = ap.parse_args()
ports = [int(p) for p in a.ports.split(",")]
results = []
events = []
t0 = time.monotonic()


def ev(name):
    events.append({"t": round(time.monotonic() - t0, 1), "event": name})


async def one(client, n):
    port = ports[n % len(ports)]
    trace = secrets.token_hex(16)
    tag = f"{a.mode}-{a.leg}-{n}-{secrets.token_hex(2)}"
    stream = random.random() < 0.3
    body = {
        "model": "gpt-real",
        "messages": [{"role": "user", "content": f"reply with the single word ok ({tag})"}],
        "max_tokens": 3,
        "stream": stream,
        "metadata": {"spend_logs_metadata": {"cost_center": tag}},
    }
    headers = {"Authorization": f"Bearer {a.key}", "traceparent": f"00-{trace}-{secrets.token_hex(8)}-01"}
    start = time.monotonic()
    status, err = None, None
    try:
        if stream:
            async with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body, headers=headers) as r:
                status = r.status_code
                async for _ in r.aiter_lines():
                    pass
        else:
            r = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, headers=headers)
            status = r.status_code
            if status != 200:
                err = r.text[:200]
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"[:200]
    results.append({"n": n, "port": port, "trace": trace, "tag": tag, "stream": stream, "status": status,
                    "latency": time.monotonic() - start, "sent_at": round(start - t0, 2), "err": err})


def worker_pids(port):
    out = subprocess.run(["bash", "-c", f"ps -eo pid,ppid,cmd | awk '$2=='$(cat ~/rig-qa93b/{a.leg}-a-set/pid)' && /spawn_main/ {{print $1}}'"],
                         capture_output=True, text=True).stdout.split()
    return out


async def chaos():
    await asyncio.sleep(20)
    ev(f"stop collector qa93b-col-{a.leg}")
    subprocess.run(["docker", "stop", "-t", "1", f"qa93b-col-{a.leg}"], capture_output=True)
    await asyncio.sleep(10)
    subprocess.run(["docker", "start", f"qa93b-col-{a.leg}"], capture_output=True)
    ev(f"start collector qa93b-col-{a.leg}")
    await asyncio.sleep(15)
    pids = worker_pids(ports[0])
    if pids:
        ev(f"kill -9 worker {pids[0]} of {len(pids)}")
        subprocess.run(["kill", "-9", pids[0]])
    await asyncio.sleep(15)
    ev(f"workers now {worker_pids(ports[0])}")


async def main():
    limits = httpx.Limits(max_connections=400, max_keepalive_connections=100)
    async with httpx.AsyncClient(timeout=120, limits=limits) as client:
        tasks = []
        if a.mode == "spike":
            await asyncio.sleep(2)
            ev(f"burst of {a.burst}")
            tasks = [asyncio.create_task(one(client, n)) for n in range(a.burst)]
        else:
            chaos_task = asyncio.create_task(chaos()) if a.chaos else None
            n = 0
            while time.monotonic() - t0 < a.seconds:
                tasks.append(asyncio.create_task(one(client, n)))
                n += 1
                await asyncio.sleep(1 / a.rps)
            if chaos_task:
                await chaos_task
        await asyncio.gather(*tasks)


asyncio.run(main())
time.sleep(20)


def check(r):
    spans = []
    for _ in range(10):
        try:
            data = httpx.get(f"http://127.0.0.1:{a.jaeger}/api/traces/{r['trace']}", timeout=10).json().get("data") or []
            spans = data[0]["spans"] if data else []
        except Exception:  # noqa: BLE001
            spans = []
        if any(t["key"] == "span.kind" and t["value"] == "server" for s in spans for t in s["tags"]):
            break
        time.sleep(2)
    server = [s for s in spans if any(t["key"] == "span.kind" and t["value"] == "server" for t in s["tags"])]
    def vals(s):
        return {t["key"].removeprefix("litellm.metadata.spend_logs_metadata."): t["value"] for t in s["tags"]
                if t["key"].startswith("litellm.metadata.spend_logs_metadata.")}
    other = sum(1 for s in spans if s not in server and vals(s))
    sv = vals(server[0]) if server else None
    return {"server_spans": len(server), "values": sv, "other_spans_with_values": other}


for r in results:
    r.update(check(r))
ok = [r for r in results if r["status"] == 200 and not r["err"]]
lat = sorted(r["latency"] for r in ok)
def pct(p):
    return round(lat[min(len(lat) - 1, int(p * len(lat)))], 3) if lat else None
own = [r for r in ok if r["values"] and r["values"].get("cost_center") == r["tag"] and r["values"].get("guardrail_echo") == "seen:" + r["tag"] and r["values"].get("guardrail_decision") == "allow"]
wrong = [r for r in results if r["values"] and r["values"].get("cost_center") not in (None, r["tag"])]
summary = {
    "leg": a.leg, "mode": a.mode, "chaos": a.chaos, "ports": ports, "sent": len(results), "ok_200": len(ok),
    "errors": {str(k): sum(1 for r in results if (r["status"], r["err"] is not None) == k) for k in {(r["status"], r["err"] is not None) for r in results if r not in ok}},
    "p50_s": pct(0.5), "p95_s": pct(0.95), "p99_s": pct(0.99), "max_s": pct(1.0),
    "server_span_found": sum(1 for r in results if r["server_spans"] >= 1),
    "duplicate_server_spans": sum(1 for r in results if r["server_spans"] > 1),
    "ok_with_own_values": len(own), "ok_without_values": sum(1 for r in ok if not r["values"]),
    "values_from_another_request": len(wrong), "other_spans_with_values": sum(r["other_spans_with_values"] for r in results),
    "events": events,
}
json.dump({"summary": summary, "results": results}, open(a.out, "w"), indent=1)
print(json.dumps(summary))
