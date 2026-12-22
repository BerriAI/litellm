"""Load, spike, scale, and chaos traffic for the paths e1b491a9e87 changes, base and head legs at the same time.

Usage: sstress5.py <label> <mode> <seconds> <rps>
  mode load:  open-loop traffic at <rps> per leg, cycling four kinds of request
  mode spike: idle, then <rps> requests at once per leg (the same four kinds), <seconds> ignored
Kinds (each with its own key per leg):
  chat-nolog       /v1/chat/completions to gpt-mini, "no-log": true
  shadow-nolog-dis /v1/responses to resp-primary (silent_model resp-shadow), "no-log": true,
                   x-litellm-disable-callbacks: langfuse
  adaptive-nolog   /v1/chat/completions to the adaptive router, "no-log": true, a 3-message history, one of 8 sessions
                   (x-litellm-session-id) in turn
  chat-plain       /v1/chat/completions to gpt-mini, plain
Legs and their proxy instances come from LEGS_JSON, e.g. {"base": [25410], "head": [25411]}; RUNS_JSON maps each port
to its run name, for the admin callback's file.
"""

import asyncio
import base64
import json
import os
import re
import sys
import time
import uuid

import httpx

S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r"
SEC = f"{S}/sec"
RUN = f"{S}/run"
OUT = "/Users/yucheng/rigs/lit11195/stamp/qa5/rig/out"
MK = open(os.path.join(SEC, "mk")).read().strip()
LF = dict(line.strip().split("=", 1) for line in open(os.path.join(SEC, "lf.env")) if "=" in line)
ADMIN = {"Authorization": f"Bearer {MK}"}
LEGS = json.loads(os.environ["LEGS_JSON"])
RUNS = json.loads(os.environ["RUNS_JSON"])
MARK = re.compile(r"pm[0-9a-f]{16}")
KINDS = ("chat-nolog", "shadow-nolog-dis", "adaptive-nolog", "chat-plain")
SESSIONS = [f"stress-{uuid.uuid4().hex[:8]}-{i}" for i in range(8)]

label, mode, seconds, rps = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
T0 = time.time()


async def mint(client, port, alias):
    r = await client.post(f"http://127.0.0.1:{port}/key/generate", headers=ADMIN, json={"key_alias": alias})
    r.raise_for_status()
    return r.json()["key"]


def request_for(kind, mark, i):
    headers = {}
    if kind == "shadow-nolog-dis":
        headers["x-litellm-disable-callbacks"] = "langfuse"
        return "/v1/responses", {"model": "resp-primary", "max_output_tokens": 40, "no-log": True,
                                 "input": f"Name one color of the sea in three words. ref {mark}"}, headers
    if kind == "adaptive-nolog":
        headers["x-litellm-session-id"] = SESSIONS[i % len(SESSIONS)]
        return "/v1/chat/completions", {"model": "adaptive", "no-log": True, "max_tokens": 20, "messages": [
            {"role": "user", "content": "Name one planet. One word."},
            {"role": "assistant", "content": "Mars"},
            {"role": "user", "content": f"Now name a color. One word. ref {mark}"}]}, headers
    body = {"model": "gpt-mini", "max_tokens": 30,
            "messages": [{"role": "user", "content": f"Name one color of the sea in three words. ref {mark}"}]}
    if kind == "chat-nolog":
        body["no-log"] = True
    return "/v1/chat/completions", body, headers


async def one(client, port, key, kind, i, records):
    mark = "pm" + uuid.uuid4().hex[:16]
    path, body, headers = request_for(kind, mark, i)
    t = time.time()
    try:
        r = await client.post(f"http://127.0.0.1:{port}{path}", json=body,
                              headers={"Authorization": f"Bearer {key}", **headers}, timeout=120)
        status = r.status_code
    except Exception as e:  # noqa: BLE001
        status = type(e).__name__
    records.append({"kind": kind, "port": port, "t": round(t - T0, 2), "lat": round(time.time() - t, 3),
                    "status": status, "mark": mark})


async def drive_leg(leg, ports, records, keys):
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
    async with httpx.AsyncClient(limits=limits, timeout=120) as client:
        for kind in KINDS:
            keys[(leg, kind)] = await mint(client, ports[0], f"{label}-{leg}-{kind}")
        await asyncio.sleep(3)
        tasks = []
        n = int(rps) if mode == "spike" else int(seconds * rps)
        start = time.time()
        for i in range(n):
            if mode != "spike":
                await asyncio.sleep(max(0.0, start + i / rps - time.time()))
            kind = KINDS[i % len(KINDS)]
            port = ports[(i // len(KINDS)) % len(ports)]
            tasks.append(asyncio.create_task(one(client, port, keys[(leg, kind)], kind, i // len(KINDS), records)))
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


def langfuse_count(alias):
    auth = base64.b64encode(f"{LF['LF_PK']}:{LF['LF_SK']}".encode()).decode()
    total, page = 0, 1
    while True:
        r = httpx.get("http://127.0.0.1:25405/api/public/observations", params={"limit": 100, "page": page},
                      headers={"Authorization": f"Basic {auth}"}, timeout=60)
        data = r.json()
        total += sum(1 for o in data.get("data") or [] if o.get("name") == f"litellm:{alias}")
        if page >= (data.get("meta") or {}).get("totalPages", 1):
            return total
        page += 1


def adaptive_state(ports):
    """Read GET /adaptive_router/state over 12 fresh connections per instance; each answer is one worker's memory."""
    seen = set()
    for port in ports:
        for _ in range(12):
            snap = httpx.get(f"http://127.0.0.1:{port}/adaptive_router/state", headers=ADMIN, timeout=30).json()["routers"][0]
            seen.add((port, snap["response_signal_updates_total"], snap["feedback_attributed_total"],
                      sum(c["samples"] for c in snap["cells"])))
    return sorted(seen)


async def main():
    records = {leg: [] for leg in LEGS}
    keys = {}
    state_before = {leg: adaptive_state(ports) for leg, ports in LEGS.items()}
    await asyncio.gather(*(drive_leg(leg, ports, records[leg], keys) for leg, ports in LEGS.items()))
    time.sleep(50)
    summary = {}
    for leg, ports in LEGS.items():
        for kind in KINDS:
            recs = [r for r in records[leg] if r["kind"] == kind]
            ok = [r for r in recs if r["status"] == 200]
            alias = f"{label}-{leg}-{kind}"
            rows = spend_rows(ports[0], keys[(leg, kind)])
            sent = {r["mark"] for r in recs}
            events = callback_events(ports, alias)
            info = httpx.get(f"http://127.0.0.1:{ports[0]}/key/info", params={"key": keys[(leg, kind)]},
                             headers=ADMIN, timeout=60).json()
            summary[f"{leg}/{kind}"] = {
                "sent": len(recs), "ok": len(ok),
                "errors": {str(s): sum(1 for r in recs if r["status"] == s) for s in {r["status"] for r in recs} - {200}},
                "p50": pct([r["lat"] for r in ok], 50), "p99": pct([r["lat"] for r in ok], 99),
                "prom_requests": prom_by_model(ports, alias, "litellm_requests_metric_total"),
                "cb_success": sum(1 for e in events if e["event"] == "success"),
                "cb_success_shadow": sum(1 for e in events if e["event"] == "success" and e.get("is_silent_experiment")),
                "cb_failure": sum(1 for e in events if e["event"] == "failure"),
                "cb_with_prompt": sum(1 for e in events if set(e.get("prompt_marks") or []) & sent),
                "langfuse_observations": langfuse_count(alias),
                "rows": len(rows),
                "rows_shadow": sum(1 for r in rows if (r.get("metadata") or {}).get("is_silent_experiment")),
                "rows_content_free": sum(1 for r in rows if (r.get("messages"), r.get("response"), r.get("proxy_server_request")) == ({}, {}, {})),
                "rows_with_prompt": len(set(MARK.findall(json.dumps(rows))) & sent),
                "key_spend": round((info.get("info") or {}).get("spend") or 0, 6),
                "rows_spend": round(sum(r.get("spend") or 0 for r in rows), 6),
            }
    state_after = {leg: adaptive_state(ports) for leg, ports in LEGS.items()}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"sstress5-{label}.json"), "w") as f:
        json.dump({"label": label, "mode": mode, "seconds": seconds, "rps": rps, "legs": LEGS, "summary": summary,
                   "adaptive_state_before": state_before, "adaptive_state_after": state_after, "records": records},
                  f, indent=1, default=str)
    for k, v in summary.items():
        print(k, json.dumps(v))
    for leg in LEGS:
        print(leg, "adaptive router state (port, response_signal_updates_total, feedback_attributed_total, samples) "
              f"before: {state_before[leg]} after: {state_after[leg]}")
        windows = {}
        for r in records[leg]:
            w = int(r["t"] // 10) * 10
            windows.setdefault(w, [0, 0])
            windows[w][0] += 1
            windows[w][1] += r["status"] == 200
        print(leg, "10s windows sent/ok:", " ".join(f"{w}s:{a}/{b}" for w, (a, b) in sorted(windows.items())))


asyncio.run(main())
