"""Requests that fail in auth while Postgres is unreachable: what the admin's callback receives per request type.

Mints one key per type on each leg, pauses this round's Postgres for 45 s, and sends no-log, header-redacted and plain
chat requests round-robin to both legs for 75 s. Then reads each leg's callback events for the 503s.
"""

import asyncio
import json
import os
import subprocess
import time
import uuid

import httpx

SEC = "$SCRATCH/qa2x/sec"
RUN = "$SCRATCH/qa2x/run"
OUT = "$HOME/rigs/lit11195/stamp/qa2/rig/out"
MK = open(os.path.join(SEC, "mk")).read().strip()
ADMIN = {"Authorization": f"Bearer {MK}"}
LEGS = {"base": (28210, "r-base"), "head": (28211, "r-head")}
TYPES = {
    "nolog": ({"no-log": True}, {}),
    "header": ({}, {"x-litellm-enable-message-redaction": "true"}),
    "plain": ({}, {}),
}


async def send(client, port, key, kind, records, t0):
    extra, headers = TYPES[kind]
    mark = "pm" + uuid.uuid4().hex[:16]
    body = {"model": "gpt-mini", "max_completion_tokens": 30,
            "messages": [{"role": "user", "content": f"Name one color of the sea in three words. ref {mark}"}], **extra}
    t = time.time()
    try:
        r = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {key}", **headers}, timeout=60)
        status, cid = r.status_code, r.headers.get("x-litellm-call-id")
    except Exception as e:
        status, cid = type(e).__name__, None
    records.append({"kind": kind, "t": round(t - t0, 1), "status": status, "mark": mark, "call_id": cid})


async def main():
    async with httpx.AsyncClient(timeout=60) as client:
        keys = {}
        for leg, (port, _) in LEGS.items():
            for kind in TYPES:
                r = await client.post(f"http://127.0.0.1:{port}/key/generate", headers=ADMIN, json={"key_alias": f"authfail2-{kind}"})
                keys[(leg, kind)] = r.json()["key"]
        await asyncio.sleep(3)
        records = {leg: [] for leg in LEGS}
        t0 = time.time()
        tasks = []
        paused = unpaused = False
        i = 0
        while time.time() - t0 < 75:
            if not paused and time.time() - t0 >= 3:
                subprocess.run(["docker", "pause", "qa2x58679-pg"], check=True)
                paused = True
                print(f"{time.time() - t0:5.1f}s Postgres paused", flush=True)
            if paused and not unpaused and time.time() - t0 >= 48:
                subprocess.run(["docker", "unpause", "qa2x58679-pg"], check=True)
                unpaused = True
                print(f"{time.time() - t0:5.1f}s Postgres unpaused", flush=True)
            kind = list(TYPES)[i % 3]
            for leg, (port, _) in LEGS.items():
                tasks.append(asyncio.create_task(send(client, port, keys[(leg, kind)], kind, records[leg], t0)))
            i += 1
            await asyncio.sleep(0.5)
        if not unpaused:
            subprocess.run(["docker", "unpause", "qa2x58679-pg"], check=True)
        await asyncio.gather(*tasks)
    time.sleep(20)
    out = {}
    for leg, (_, run) in LEGS.items():
        events = [json.loads(l) for l in open(os.path.join(RUN, run, "cb", "events.jsonl"))]
        by_mark = {}
        for e in events:
            for m in e.get("prompt_marks") or []:
                by_mark.setdefault(m, []).append(e)
        summary = {}
        for kind in TYPES:
            recs = [r for r in records[leg] if r["kind"] == kind]
            failed = [r for r in recs if r["status"] != 200]
            failed_cb = [e for r in failed for e in by_mark.get(r["mark"], [])]
            cids = {r["call_id"] for r in failed if r["call_id"]}
            failed_cb_any = [e for e in events if e.get("call_id") in cids]
            summary[kind] = {
                "sent": len(recs),
                "status": {str(s): sum(1 for r in recs if r["status"] == s) for s in {r["status"] for r in recs}},
                "failed_requests_whose_prompt_reached_callback": len({r["mark"] for r in failed if by_mark.get(r["mark"])}),
                "callback_failure_events_for_failed_requests": len(failed_cb_any),
                "example_slo_messages": (failed_cb[0].get("slo_messages") if failed_cb else
                                         (failed_cb_any[0].get("slo_messages") if failed_cb_any else None)),
            }
        out[leg] = {"summary": summary, "records": records[leg]}
        print(leg, json.dumps(summary))
    with open(os.path.join(OUT, "authfail2.json"), "w") as f:
        json.dump(out, f, indent=1)


asyncio.run(main())
