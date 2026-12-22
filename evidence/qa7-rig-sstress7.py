"""Load and spike traffic for the silent model shadow paths d208bd063d2 changes, base and head legs at the same time.

Usage: sstress6.py <label> <mode> <seconds> <rps>
  mode load:  open-loop traffic at <rps> per leg for <seconds>, cycling seven kinds of request
  mode spike: idle, then <rps> requests at once per leg (the same seven kinds), <seconds> ignored
Kinds (each with its own key per leg):
  chat-nolog         /v1/chat/completions to gpt-mini, "no-log": true
  resp-shadow-dis    /v1/responses to resp-primary (silent_model resp-shadow), "no-log": true,
                     x-litellm-disable-callbacks: langfuse
  msg-shadow-dis     /v1/messages to msg-primary (silent_model msg-shadow), the same
  keyprom-shadow-dis /v1/responses to resp-primary, the same, from a key whose metadata sets
                     litellm_disabled_callbacks: ["prometheus"]
  guard-shadow-dis   /v1/responses to resp-g-primary (both deployments run the post-call tenant-guard), the same, with
                     x-tenant-id: <a value unique to the request>
  chat-plain         /v1/chat/completions to gpt-mini, plain
  keymixed-shadow-dis /v1/messages to msg-primary, "no-log": true, x-litellm-disable-callbacks: langfuse, from a key whose
                     metadata sets litellm_disabled_callbacks: ["prometheus", 123, null]
Legs come from LEGS_JSON, e.g. {"base": 27510, "head": 27511}; RUNS_JSON maps each port to its run name.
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

S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa7r"
SEC = f"{S}/sec"
RUN = f"{S}/run"
GR_CALLS = f"{RUN}/gr/guardrail-calls.jsonl"
OUT = "/Users/yucheng/rigs/lit11195/stamp/qa7/rig/out"
MK = open(os.path.join(SEC, "mk")).read().strip()
LF = dict(line.strip().split("=", 1) for line in open(os.path.join(SEC, "lf.env")) if "=" in line)
ADMIN = {"Authorization": f"Bearer {MK}"}
LEGS = json.loads(os.environ["LEGS_JSON"])
RUNS = json.loads(os.environ["RUNS_JSON"])
MARK = re.compile(r"pm[0-9a-f]{16}")
KINDS = ("chat-nolog", "resp-shadow-dis", "msg-shadow-dis", "keyprom-shadow-dis", "guard-shadow-dis", "chat-plain",
         "keymixed-shadow-dis")
SHADOWS = frozenset({"resp-shadow", "msg-shadow", "resp-g-shadow"})
PROMPT = "Name one color of the sea in three words. ref {mark}"

label, mode, seconds, rps = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
T0 = time.time()


async def mint(client, port, alias, kind):
    body = {"key_alias": alias}
    if kind == "keyprom-shadow-dis":
        body["metadata"] = {"litellm_disabled_callbacks": ["prometheus"]}
    if kind == "keymixed-shadow-dis":
        body["metadata"] = {"litellm_disabled_callbacks": ["prometheus", 123, None]}
    r = await client.post(f"http://127.0.0.1:{port}/key/generate", headers=ADMIN, json=body)
    r.raise_for_status()
    return r.json()["key"]


def request_for(kind, mark, tenant):
    if kind in ("chat-nolog", "chat-plain"):
        body = {"model": "gpt-mini", "max_tokens": 30, "messages": [{"role": "user", "content": PROMPT.format(mark=mark)}]}
        return "/v1/chat/completions", {**body, **({"no-log": True} if kind == "chat-nolog" else {})}, {}
    headers = {"x-litellm-disable-callbacks": "langfuse"}
    if kind in ("msg-shadow-dis", "keymixed-shadow-dis"):
        return "/v1/messages", {"model": "msg-primary", "max_tokens": 40, "no-log": True,
                                "messages": [{"role": "user", "content": PROMPT.format(mark=mark)}]}, headers
    model = "resp-g-primary" if kind == "guard-shadow-dis" else "resp-primary"
    if kind == "guard-shadow-dis":
        headers["x-tenant-id"] = tenant
    return "/v1/responses", {"model": model, "max_output_tokens": 40, "no-log": True,
                             "input": PROMPT.format(mark=mark)}, headers


async def one(client, port, key, kind, records):
    mark = "pm" + uuid.uuid4().hex[:16]
    tenant = "t-" + uuid.uuid4().hex[:12]
    path, body, headers = request_for(kind, mark, tenant)
    t = time.time()
    call_id = None
    try:
        r = await client.post(f"http://127.0.0.1:{port}{path}", json=body,
                              headers={"Authorization": f"Bearer {key}", **headers}, timeout=120)
        status = r.status_code
        call_id = r.headers.get("x-litellm-call-id")
    except Exception as e:  # noqa: BLE001
        status = type(e).__name__
    records.append({"kind": kind, "port": port, "t": round(t - T0, 2), "lat": round(time.time() - t, 3),
                    "status": status, "mark": mark, "tenant": tenant if kind == "guard-shadow-dis" else None,
                    "call_id": call_id})


async def drive_leg(leg, port, records, keys):
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
    async with httpx.AsyncClient(limits=limits, timeout=120) as client:
        for kind in KINDS:
            keys[(leg, kind)] = await mint(client, port, f"{label}-{leg}-{kind}", kind)
        await asyncio.sleep(3)
        tasks = []
        n = int(rps) if mode == "spike" else int(seconds * rps)
        start = time.time()
        for i in range(n):
            if mode != "spike":
                await asyncio.sleep(max(0.0, start + i / rps - time.time()))
            kind = KINDS[i % len(KINDS)]
            tasks.append(asyncio.create_task(one(client, port, keys[(leg, kind)], kind, records)))
        await asyncio.gather(*tasks)


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))], 2)


def role(model_group):
    return "shadow" if model_group in SHADOWS else "primary"


def prom_by_role(port, alias):
    out = {}
    text = httpx.get(f"http://127.0.0.1:{port}/metrics/", headers=ADMIN, timeout=60, follow_redirects=True).text
    for line in text.splitlines():
        if line.startswith("litellm_requests_metric_total{") and f'api_key_alias="{alias}"' in line:
            model = re.search(r'requested_model="([^"]*)"', line)
            k = role(model.group(1) if model else "")
            out[k] = out.get(k, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def spend_rows(port, key):
    rows = httpx.get(f"http://127.0.0.1:{port}/spend/logs", params={"api_key": key}, headers=ADMIN, timeout=120).json()
    return rows if isinstance(rows, list) else []


def callback_events(port, alias):
    path = os.path.join(RUN, RUNS[str(port)], "cb", "events.jsonl")
    return [e for e in map(json.loads, open(path)) if e.get("key_alias") == alias] if os.path.exists(path) else []


def langfuse_count(alias):
    auth = base64.b64encode(f"{LF['LF_PK']}:{LF['LF_SK']}".encode()).decode()
    r = httpx.get("http://127.0.0.1:27505/api/public/observations", params={"name": f"litellm:{alias}", "limit": 1},
                  headers={"Authorization": f"Basic {auth}"}, timeout=60)
    return (r.json().get("meta") or {}).get("totalItems")


def guardrail_check(leg, alias, recs):
    calls = [c for c in map(json.loads, open(GR_CALLS)) if c.get("leg") == leg and c.get("key_alias") == alias]
    client_ids = {r["call_id"] for r in recs}
    tenant_of_call = {r["call_id"]: r["tenant"] for r in recs}
    sent_tenants = {r["tenant"] for r in recs if r["status"] == 200}
    primary = [c for c in calls if c["litellm_call_id"] in client_ids]
    shadow = [c for c in calls if c["litellm_call_id"] not in client_ids]

    def tenant(c):
        h = c.get("request_headers")
        return h.get("x-tenant-id") if isinstance(h, dict) else None

    return {
        "calls": len(calls),
        "primary_calls": len(primary),
        "primary_own_tenant": sum(1 for c in primary if tenant(c) == tenant_of_call.get(c["litellm_call_id"])),
        "shadow_calls": len(shadow),
        "shadow_with_a_sent_tenant": sum(1 for c in shadow if tenant(c) in sent_tenants),
        "shadow_distinct_tenants": len({tenant(c) for c in shadow}),
        "shadow_without_tenant": sum(1 for c in shadow if tenant(c) is None),
        "shadow_header_names": sorted({",".join(sorted(c["request_headers"])) for c in shadow
                                       if isinstance(c.get("request_headers"), dict)}),
    }


async def main():
    records = {leg: [] for leg in LEGS}
    keys = {}
    await asyncio.gather(*(drive_leg(leg, port, records[leg], keys) for leg, port in LEGS.items()))
    time.sleep(50)
    summary = {}
    for leg, port in LEGS.items():
        for kind in KINDS:
            recs = [r for r in records[leg] if r["kind"] == kind]
            ok = [r for r in recs if r["status"] == 200]
            alias = f"{label}-{leg}-{kind}"
            rows = spend_rows(port, keys[(leg, kind)])
            sent = {r["mark"] for r in recs}
            events = callback_events(port, alias)
            summary[f"{leg}/{kind}"] = {
                "sent": len(recs), "ok": len(ok),
                "errors": {str(s): sum(1 for r in recs if r["status"] == s) for s in {r["status"] for r in recs} - {200}},
                "p50": pct([r["lat"] for r in ok], 50), "p99": pct([r["lat"] for r in ok], 99),
                "prom_requests": prom_by_role(port, alias),
                "cb_success_primary": sum(1 for e in events if e["event"] == "success" and not e.get("is_silent_experiment")),
                "cb_success_shadow": sum(1 for e in events if e["event"] == "success" and e.get("is_silent_experiment")),
                "cb_failure": sum(1 for e in events if e["event"] == "failure"),
                "cb_with_prompt": sum(1 for e in events if set(e.get("prompt_marks") or []) & sent),
                "langfuse_observations": langfuse_count(alias),
                "rows": len(rows),
                "rows_shadow": sum(1 for r in rows if (r.get("metadata") or {}).get("is_silent_experiment")),
                "rows_content_free": sum(1 for r in rows if (r.get("messages"), r.get("response"), r.get("proxy_server_request")) == ({}, {}, {})),
                "rows_with_prompt": len(set(MARK.findall(json.dumps(rows))) & sent),
                **({"guardrail": guardrail_check(leg, alias, recs)} if kind == "guard-shadow-dis" else {}),
            }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"sstress7-{label}.json"), "w") as f:
        json.dump({"label": label, "mode": mode, "seconds": seconds, "rps": rps, "legs": LEGS, "summary": summary,
                   "records": records}, f, indent=1, default=str)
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
