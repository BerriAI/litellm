"""Credential revoke under traffic: a key sends no-log requests, the admin deletes it, and the key keeps sending.

Usage: revoke.py <label>   (legs from LEGS_JSON, first port of each leg; run dirs from RUNS_JSON)
Prints what the client saw over time and what each admin surface recorded for the key.
"""

import asyncio
import json
import os
import re
import sys
import time
import uuid

import httpx

SEC = "$SCRATCH/qa3r/sec"
RUN = "$SCRATCH/qa3r/run"
OUT = "$HOME/rigs/lit11195/stamp/qa3/rig/out"
MK = open(os.path.join(SEC, "mk")).read().strip()
ADMIN = {"Authorization": f"Bearer {MK}"}
LEGS = json.loads(os.environ["LEGS_JSON"])
RUNS = json.loads(os.environ["RUNS_JSON"])
MARK = re.compile(r"pm[0-9a-f]{16}")
label = sys.argv[1]
alias = f"{label}-nolog"


async def send(client, port, key, records, t0):
    mark = "pm" + uuid.uuid4().hex[:16]
    body = {"model": "gpt-mini", "max_completion_tokens": 60, "no-log": True,
            "messages": [{"role": "user", "content": f"Name one color of the sea in three words. ref {mark}"}]}
    t = time.time()
    try:
        r = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {key}"}, timeout=120)
        status, err = r.status_code, (r.json().get("error") or {}).get("message", "")[:90] if r.status_code != 200 else ""
    except Exception as e:
        status, err = type(e).__name__, ""
    records.append({"t": round(t - t0, 1), "status": status, "error": err, "mark": mark})


async def leg(name, port, out):
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"http://127.0.0.1:{port}/key/generate", headers=ADMIN, json={"key_alias": alias})
        key = r.json()["key"]
        await asyncio.sleep(3)
        records, t0 = [], time.time()
        for _ in range(5):
            await send(client, port, key, records, t0)
            await asyncio.sleep(1)
        d = await client.post(f"http://127.0.0.1:{port}/key/delete", headers=ADMIN, json={"keys": [key]})
        deleted_at = round(time.time() - t0, 1)
        tasks = []
        for i in range(36):
            tasks.append(asyncio.create_task(send(client, port, key, records, t0)))
            await asyncio.sleep(2)
        await asyncio.gather(*tasks)
        out[name] = {"port": port, "key": key, "delete_status": d.status_code, "deleted_at": deleted_at,
                     "records": sorted(records, key=lambda x: x["t"])}


def prom(port, metric):
    text = httpx.get(f"http://127.0.0.1:{port}/metrics/", headers=ADMIN, timeout=60, follow_redirects=True).text
    return sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines()
               if l.startswith(metric + "{") and f'api_key_alias="{alias}"' in l)


async def main():
    out = {}
    await asyncio.gather(*(leg(name, ports[0], out) for name, ports in LEGS.items()))
    time.sleep(40)
    for name, ports in LEGS.items():
        o = out[name]
        recs = o["records"]
        rows = httpx.get(f"http://127.0.0.1:{o['port']}/spend/logs", params={"api_key": o["key"]},
                         headers=ADMIN, timeout=120).json()
        rows = rows if isinstance(rows, list) else []
        events = []
        for p in ports:
            path = os.path.join(RUN, RUNS[str(p)], "cb", "events.jsonl")
            if os.path.exists(path):
                events += [e for e in map(json.loads, open(path)) if e.get("key_alias") == alias]
        after = [r for r in recs if r["t"] >= o["deleted_at"]]
        first_401 = next((r["t"] for r in after if r["status"] == 401), None)
        o["summary"] = {
            "before_delete": f'{sum(r["status"] == 200 for r in recs if r["t"] < o["deleted_at"])}/'
                             f'{sum(1 for r in recs if r["t"] < o["deleted_at"])} ok',
            "after_delete": {str(s): sum(r["status"] == s for r in after) for s in {r["status"] for r in after}},
            "first_401_s_after_delete": None if first_401 is None else round(first_401 - o["deleted_at"], 1),
            "error_text": next((r["error"] for r in after if r["status"] == 401), ""),
            "prom_requests": prom(o["port"], "litellm_requests_metric_total"),
            "spend_rows": len(rows),
            "spend_rows_by_status": {s: sum(r.get("status") == s for r in rows) for s in {r.get("status") for r in rows}},
            "spend_rows_with_prompt": len(set(MARK.findall(json.dumps(rows)))),
            "cb": {e: sum(x["event"] == e for x in events) for e in {x["event"] for x in events}},
            "cb_with_prompt": sum(1 for e in events if e.get("prompt_marks")),
        }
        o.pop("key")
        print(name, json.dumps(o["summary"]))
    with open(os.path.join(OUT, f"revoke-{label}.json"), "w") as f:
        json.dump(out, f, indent=1)


asyncio.run(main())
