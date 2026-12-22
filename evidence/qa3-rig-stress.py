"""Load, spike, scale, and chaos traffic against the base and head legs at the same time, then each leg's accounting.

Usage: stress.py <label> <mode> <seconds> <rps> [chaos]
  mode load:  open-loop chat traffic at <rps> per leg, half "no-log": true and half plain
  mode spike: idle, then <rps> requests at once per leg (half no-log), <seconds> ignored
Legs and their proxy instances come from LEGS_JSON, e.g. {"base": [29310, 29312], "head": [29311, 29313]}.
With chaos, a second stream of no-log requests goes to gpt-mini-fwd (the provider front the chaos script cuts).
"""

import asyncio
import json
import os
import re
import statistics
import sys
import time
import uuid

import httpx

SEC = "$SCRATCH/qa3r/sec"
RUN = "$SCRATCH/qa3r/run"
OUT = "$HOME/rigs/lit11195/stamp/qa3/rig/out"
MK = open(os.path.join(SEC, "mk")).read().strip()
ADMIN = {"Authorization": f"Bearer {MK}"}
LEGS = json.loads(os.environ.get("LEGS_JSON", '{"base": [29310], "head": [29311]}'))
RUNS = json.loads(os.environ.get("RUNS_JSON", '{"29310": "r-base", "29311": "r-head"}'))
MARK = re.compile(r"pm[0-9a-f]{16}")

label, mode, seconds, rps = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
chaos = len(sys.argv) > 5 and sys.argv[5] == "chaos"
T0 = time.time()


async def mint(client, port, alias):
    r = await client.post(f"http://127.0.0.1:{port}/key/generate", headers=ADMIN, json={"key_alias": alias})
    r.raise_for_status()
    return r.json()["key"]


async def one(client, port, key, kind, model, records):
    mark = "pm" + uuid.uuid4().hex[:16]
    body = {"model": model, "max_completion_tokens": 60,
            "messages": [{"role": "user", "content": f"Name one color of the sea in three words. ref {mark}"}]}
    if kind != "plain":
        body["no-log"] = True
    t = time.time()
    try:
        r = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {key}"}, timeout=120)
        status = r.status_code
    except Exception as e:
        status = type(e).__name__
    records.append({"kind": kind, "port": port, "t": round(t - T0, 2), "lat": round(time.time() - t, 3),
                    "status": status, "mark": mark})


async def drive_leg(leg, ports, records, keys):
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
    async with httpx.AsyncClient(limits=limits, timeout=120) as client:
        kinds = ["nolog", "plain"] + (["fwd-nolog"] if chaos else [])
        for kind in kinds:
            keys[(leg, kind)] = await mint(client, ports[0], f"{label}-{kind}")
        await asyncio.sleep(3)
        tasks = []
        if mode == "spike":
            for i in range(int(rps)):
                kind = "nolog" if i % 2 == 0 else "plain"
                tasks.append(asyncio.create_task(one(client, ports[i % len(ports)], keys[(leg, kind)], kind, "gpt-mini", records)))
        else:
            n = int(seconds * rps)
            start = time.time()
            for i in range(n):
                await asyncio.sleep(max(0.0, start + i / rps - time.time()))
                kind = "nolog" if i % 2 == 0 else "plain"
                port = ports[(i // 2) % len(ports)]
                tasks.append(asyncio.create_task(one(client, port, keys[(leg, kind)], kind, "gpt-mini", records)))
                if chaos and i % int(rps) == 0:
                    tasks.append(asyncio.create_task(
                        one(client, port, keys[(leg, "fwd-nolog")], "fwd-nolog", "gpt-mini-fwd", records)))
        await asyncio.gather(*tasks)


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))], 2)


def prom_sum(ports, alias, metric):
    total = 0.0
    for port in ports:
        text = httpx.get(f"http://127.0.0.1:{port}/metrics/", headers=ADMIN, timeout=60, follow_redirects=True).text
        for line in text.splitlines():
            if line.startswith(metric + "{") and f'api_key_alias="{alias}"' in line:
                total += float(line.rsplit(" ", 1)[1])
    return total


def spend_rows(port, key):
    rows = httpx.get(f"http://127.0.0.1:{port}/spend/logs", params={"api_key": key}, headers=ADMIN, timeout=120).json()
    return rows if isinstance(rows, list) else []


def callback_events(ports, alias):
    events = []
    for port in ports:
        path = os.path.join(RUN, RUNS[str(port)], "cb", "events.jsonl")
        if os.path.exists(path):
            events += [e for e in map(json.loads, open(path)) if e.get("key_alias") == alias]
    return events


async def main():
    records = {leg: [] for leg in LEGS}
    keys = {}
    await asyncio.gather(*(drive_leg(leg, ports, records[leg], keys) for leg, ports in LEGS.items()))
    time.sleep(40)
    summary = {}
    for leg, ports in LEGS.items():
        for kind in ["nolog", "plain"] + (["fwd-nolog"] if chaos else []):
            recs = [r for r in records[leg] if r["kind"] == kind]
            ok = [r for r in recs if r["status"] == 200]
            alias = f"{label}-{kind}"
            rows = spend_rows(ports[0], keys[(leg, kind)])
            blob = json.dumps(rows)
            events = callback_events(ports, alias)
            info = httpx.get(f"http://127.0.0.1:{ports[0]}/key/info", params={"key": keys[(leg, kind)]},
                             headers=ADMIN, timeout=60).json()
            summary[f"{leg}/{kind}"] = {
                "sent": len(recs), "ok": len(ok),
                "errors": {str(s): sum(1 for r in recs if r["status"] == s) for s in {r["status"] for r in recs} - {200}},
                "p50": pct([r["lat"] for r in ok], 50), "p99": pct([r["lat"] for r in ok], 99),
                "prom_requests": prom_sum(ports, alias, "litellm_requests_metric_total"),
                "prom_spend": round(prom_sum(ports, alias, "litellm_spend_metric_total"), 6),
                "spend_rows": len(rows),
                "spend_rows_success": sum(1 for r in rows if r.get("status") == "success"),
                "spend_rows_failure": sum(1 for r in rows if r.get("status") == "failure"),
                "spend_rows_with_prompt": len(set(MARK.findall(blob))),
                "failure_row_prompt_tokens": sorted({r.get("prompt_tokens") for r in rows if r.get("status") == "failure"},
                                                    key=lambda v: (v is None, v)),
                "key_spend": round((info.get("info") or {}).get("spend") or 0, 6),
                "cb_success": sum(1 for e in events if e["event"] == "success"),
                "cb_failure": sum(1 for e in events if e["event"] == "failure"),
                "cb_with_prompt": sum(1 for e in events if e.get("prompt_marks")),
            }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"stress-{label}.json"), "w") as f:
        json.dump({"label": label, "mode": mode, "seconds": seconds, "rps": rps, "chaos": chaos, "legs": LEGS,
                   "summary": summary, "records": records}, f, indent=1, default=str)
    for k, v in summary.items():
        print(k, json.dumps(v))
    if chaos:
        for leg in LEGS:
            windows = {}
            for r in records[leg]:
                w = int(r["t"] // 10) * 10
                windows.setdefault(w, [0, 0])
                windows[w][0] += 1
                windows[w][1] += r["status"] == 200
            print(leg, "10s windows sent/ok:", " ".join(f"{w}s:{a}/{b}" for w, (a, b) in sorted(windows.items())))


asyncio.run(main())
