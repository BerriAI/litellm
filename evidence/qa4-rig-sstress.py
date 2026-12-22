"""Load, spike, scale, and chaos traffic on the silent model shadow path, base and head legs at the same time.

Usage: sstress.py <label> <mode> <seconds> <rps> [surface]
  mode load:  open-loop traffic at <rps> per leg, half "no-log": true and half plain
  mode spike: idle, then <rps> requests at once per leg (half no-log), <seconds> ignored
  surface: responses (model resp-primary, shadow resp-shadow) or messages (msg-primary, shadow msg-shadow)
Legs and their proxy instances come from LEGS_JSON, e.g. {"base": [25310], "head": [25311]}; RUNS_JSON maps each
port to its run name, for the admin callback's file. Every request mints nothing: one key per leg and kind.
"""

import asyncio
import json
import os
import re
import sys
import time
import uuid

import httpx

S = "$SCRATCH/qa4r"
SEC = f"{S}/sec"
RUN = f"{S}/run"
OUT = "$HOME/rigs/lit11195/stamp/qa4/rig/out"
MK = open(os.path.join(SEC, "mk")).read().strip()
ADMIN = {"Authorization": f"Bearer {MK}"}
LEGS = json.loads(os.environ["LEGS_JSON"])
RUNS = json.loads(os.environ["RUNS_JSON"])
MARK = re.compile(r"pm[0-9a-f]{16}")

label, mode, seconds, rps = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
surface = sys.argv[5] if len(sys.argv) > 5 else "responses"
PRIMARY, SHADOW = ("resp-primary", "resp-shadow") if surface == "responses" else ("msg-primary", "msg-shadow")
T0 = time.time()


async def mint(client, port, alias):
    r = await client.post(f"http://127.0.0.1:{port}/key/generate", headers=ADMIN, json={"key_alias": alias})
    r.raise_for_status()
    return r.json()["key"]


async def one(client, port, key, kind, records):
    mark, ins = "pm" + uuid.uuid4().hex[:16], "pm" + uuid.uuid4().hex[:16]
    if surface == "responses":
        path = "/v1/responses"
        body = {"model": PRIMARY, "max_output_tokens": 60, "instructions": f"Answer in three words. ins {ins}",
                "input": f"Name one color of the sea. ref {mark}"}
    else:
        path = "/v1/messages"
        body = {"model": PRIMARY, "max_tokens": 60, "system": f"Answer in three words. sys {ins}",
                "messages": [{"role": "user", "content": f"Name one color of the sea. ref {mark}"}]}
    if kind == "nolog":
        body["no-log"] = True
    t = time.time()
    try:
        r = await client.post(f"http://127.0.0.1:{port}{path}", json=body,
                              headers={"Authorization": f"Bearer {key}"}, timeout=120)
        status = r.status_code
    except Exception as e:  # noqa: BLE001
        status = type(e).__name__
    records.append({"kind": kind, "port": port, "t": round(t - T0, 2), "lat": round(time.time() - t, 3),
                    "status": status, "mark": mark, "ins": ins})


async def drive_leg(leg, ports, records, keys):
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
    async with httpx.AsyncClient(limits=limits, timeout=120) as client:
        for kind in ("nolog", "plain"):
            keys[(leg, kind)] = await mint(client, ports[0], f"{label}-{kind}")
        await asyncio.sleep(3)
        tasks = []
        if mode == "spike":
            for i in range(int(rps)):
                kind = "nolog" if i % 2 == 0 else "plain"
                tasks.append(asyncio.create_task(one(client, ports[i % len(ports)], keys[(leg, kind)], kind, records)))
        else:
            n = int(seconds * rps)
            start = time.time()
            for i in range(n):
                await asyncio.sleep(max(0.0, start + i / rps - time.time()))
                kind = "nolog" if i % 2 == 0 else "plain"
                port = ports[(i // 2) % len(ports)]
                tasks.append(asyncio.create_task(one(client, port, keys[(leg, kind)], kind, records)))
        await asyncio.gather(*tasks)


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))], 2)


def prom_by_model(ports, alias, metric):
    out = {}
    for port in ports:
        text = httpx.get(f"http://127.0.0.1:{port}/metrics/", headers=ADMIN, timeout=60, follow_redirects=True).text
        for line in text.splitlines():
            if line.startswith(metric + "{") and f'api_key_alias="{alias}"' in line:
                model = re.search(r'requested_model="([^"]*)"', line)
                k = model.group(1) if model else ""
                out[k] = out.get(k, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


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
    time.sleep(45)
    summary = {}
    for leg, ports in LEGS.items():
        for kind in ("nolog", "plain"):
            recs = [r for r in records[leg] if r["kind"] == kind]
            ok = [r for r in recs if r["status"] == 200]
            alias = f"{label}-{kind}"
            rows = spend_rows(ports[0], keys[(leg, kind)])
            sent_prompt = {r["mark"] for r in recs}
            sent_ins = {r["ins"] for r in recs}
            row_marks = set(MARK.findall(json.dumps(rows))) & (sent_prompt | sent_ins)
            events = callback_events(ports, alias)
            info = httpx.get(f"http://127.0.0.1:{ports[0]}/key/info", params={"key": keys[(leg, kind)]},
                             headers=ADMIN, timeout=60).json()
            shadow_rows = [r for r in rows if (r.get("metadata") or {}).get("is_silent_experiment")]
            primary_rows = [r for r in rows if not (r.get("metadata") or {}).get("is_silent_experiment")]
            summary[f"{leg}/{kind}"] = {
                "sent": len(recs), "ok": len(ok),
                "errors": {str(s): sum(1 for r in recs if r["status"] == s) for s in {r["status"] for r in recs} - {200}},
                "p50": pct([r["lat"] for r in ok], 50), "p99": pct([r["lat"] for r in ok], 99),
                "prom_requests": prom_by_model(ports, alias, "litellm_requests_metric_total"),
                "rows_primary": len(primary_rows), "rows_shadow": len(shadow_rows),
                "rows_content_free": sum(1 for r in rows if (r.get("messages"), r.get("response"), r.get("proxy_server_request")) == ({}, {}, {})),
                "rows_with_prompt": len(row_marks),
                "key_spend": round((info.get("info") or {}).get("spend") or 0, 6),
                "rows_spend": round(sum(r.get("spend") or 0 for r in rows), 6),
                "cb_success_primary": sum(1 for e in events if e["event"] == "success" and not e.get("is_silent_experiment")),
                "cb_success_shadow": sum(1 for e in events if e["event"] == "success" and e.get("is_silent_experiment")),
                "cb_failure": sum(1 for e in events if e["event"] == "failure"),
                "cb_with_prompt": sum(1 for e in events if set(e.get("prompt_marks") or []) & sent_prompt),
                "cb_with_instructions_or_system": sum(1 for e in events if set(e.get("prompt_marks") or []) & sent_ins),
            }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"sstress-{label}.json"), "w") as f:
        json.dump({"label": label, "mode": mode, "seconds": seconds, "rps": rps, "surface": surface, "legs": LEGS,
                   "summary": summary, "records": records}, f, indent=1, default=str)
    for k, v in summary.items():
        print(k, json.dumps(v))
    for leg in LEGS:
        windows = {}
        for r in records[leg]:
            w = int(r["t"] // 10) * 10
            windows.setdefault(w, [0, 0])
            windows[w][0] += 1
            windows[w][1] += r["status"] == 200
        print(leg, "10s windows sent/ok:", " ".join(f"{w}s:{a}/{b}" for w, (a, b) in sorted(windows.items())))


asyncio.run(main())
