"""Burst and Redis-outage check on one redact-mode proxy. usage: burst.py <port> <label> <out.json>
Phase burst: 50 no-log and 50 plain chat completions at once (distinct prompts, so no cache hits).
Phase outage: the leg's own Redis (the response cache) is stopped, 10 no-log + 10 plain requests run, Redis is started
again on the same port, and 5 + 5 more requests run."""
import asyncio, json, os, signal, subprocess, sys, time, uuid

import httpx, openai

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
ADMIN = {"Authorization": "Bearer sk-<rig master key>"}
D = f"/tmp/lit11195-qa-{LABEL}"
REDISPORT = int(PORT) + 1
admin = httpx.Client(base_url=BASE, headers=ADMIN, timeout=120)


def new_key(alias):
    return admin.post("/key/generate", json={"key_alias": alias}).json()["key"]


async def one(client, nolog, tag):
    p = "pm" + uuid.uuid4().hex
    t = time.monotonic()
    try:
        r = await client.chat.completions.with_raw_response.create(
            model="gpt-mini", messages=[{"role": "user", "content": f"ref {p}. Reply with the word ok."}], extra_body={"no-log": True} if nolog else {})
        return {"tag": tag, "nolog": nolog, "marker": p, "status": r.status_code, "ok": bool(r.parse().choices[0].message.content),
                "call_id": r.headers.get("x-litellm-call-id"), "secs": round(time.monotonic() - t, 2)}
    except (openai.APIStatusError, openai.APITimeoutError, openai.APIConnectionError) as e:
        return {"tag": tag, "nolog": nolog, "marker": p, "status": getattr(e, "status_code", type(e).__name__), "ok": False, "call_id": None, "secs": round(time.monotonic() - t, 2), "err": str(e)[:200]}


async def phase(tag, n_nolog, n_plain, key):
    c = openai.AsyncOpenAI(base_url=f"{BASE}/v1", api_key=key, max_retries=0, timeout=120)
    t = time.monotonic()
    res = await asyncio.gather(*[one(c, True, tag) for _ in range(n_nolog)], *[one(c, False, tag) for _ in range(n_plain)])
    return res, round(time.monotonic() - t, 2)


results = {}
burst_alias = f"qa-{LABEL}-burst-{uuid.uuid4().hex[:6]}"
burst_key = new_key(burst_alias)
runs, wall = asyncio.run(phase("burst", 50, 50, burst_key))
results["burst_wall_secs"] = wall
redis_pid = int(open(f"{D}/redis.pid").read().strip())
os.kill(redis_pid, signal.SIGTERM)
time.sleep(2)
out_alias = f"qa-{LABEL}-outage-{uuid.uuid4().hex[:6]}"
out_key = new_key(out_alias)
o_runs, o_wall = asyncio.run(phase("redis_down", 10, 10, out_key))
subprocess.run(["redis-server", "--port", str(REDISPORT), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no", "--daemonize", "yes",
                "--pidfile", f"{D}/redis.pid", "--logfile", f"{D}/redis.log"], check=True)
time.sleep(5)
r_runs, r_wall = asyncio.run(phase("redis_back", 5, 5, out_key))
runs += o_runs + r_runs
time.sleep(30)
lines = open(f"{D}/sink.jsonl").read().splitlines()
events = [e for line in lines for b in [json.loads(line)["body"]] if b.startswith("[") for e in json.loads(b)]
by_call = {}
for e in events:
    by_call.setdefault(e.get("litellm_call_id"), []).append(e)
pages = {}
for k in (burst_key, out_key):
    page = admin.get("/spend/logs", params={"api_key": k}).json()
    pages[k] = page if isinstance(page, list) else []
rows = pages[burst_key] + pages[out_key]
spend_text = json.dumps(rows)
for run in runs:
    mine = by_call.get(run["call_id"], []) if run["call_id"] else []
    run["sink_events"] = len(mine)
    run["sink_prompt"] = run["marker"] in json.dumps(mine)
    run["spend_prompt"] = run["marker"] in spend_text
metrics = admin.get("/metrics/").text
summary = {}
for tag in ("burst", "redis_down", "redis_back"):
    for nolog in (True, False):
        g = [r for r in runs if r["tag"] == tag and r["nolog"] == nolog]
        secs = sorted(r["secs"] for r in g)
        summary[f"{tag}/{'nolog' if nolog else 'plain'}"] = {
            "n": len(g), "statuses": sorted({str(r["status"]) for r in g}), "client_ok": sum(r["ok"] for r in g),
            "sink_events": sum(r["sink_events"] for r in g), "sink_prompt": sum(r["sink_prompt"] for r in g),
            "spend_prompt": sum(r["spend_prompt"] for r in g),
            "p50_s": secs[len(secs) // 2] if secs else None, "max_s": secs[-1] if secs else None}
summary["burst_wall_secs"] = wall
summary["outage_wall_secs"] = o_wall
summary["recovery_wall_secs"] = r_wall
summary["spend_rows_burst_key"] = len(pages[burst_key])
summary["spend_rows_outage_key"] = len(pages[out_key])
summary["prom_requests_burst_key"] = sum(float(l.rsplit(" ", 1)[1]) for l in metrics.splitlines() if burst_alias in l and l.startswith("litellm_requests_metric_total"))
summary["prom_requests_outage_key"] = sum(float(l.rsplit(" ", 1)[1]) for l in metrics.splitlines() if out_alias in l and l.startswith("litellm_requests_metric_total"))
summary["proxy_alive"] = subprocess.run(["kill", "-0", open(f"{D}/proxy.pid").read().strip()]).returncode == 0
json.dump({"summary": summary, "runs": runs}, open(OUT, "w"), indent=1)
print(json.dumps(summary, indent=1))
