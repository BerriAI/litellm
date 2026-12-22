"""burst.py <outdir> <variant>: concurrent requests per side; every server span must carry only its own request's values."""
import asyncio
import json
import os
import secrets
import sys
import time

import httpx

OUT, VARIANT = sys.argv[1], sys.argv[2]
R = os.path.expanduser("~/rig-lpr93b")
PORT = {"a": 24720, "b": 24721}
P = "litellm.metadata.spend_logs_metadata."
os.makedirs(OUT, exist_ok=True)
RUN = secrets.token_hex(3)


async def setup(c, side):
    mk = open(f"{R}/mk-{side}").read().strip()
    h = {"Authorization": f"Bearer {mk}"}
    r = await c.post(f"http://127.0.0.1:{PORT[side]}/team/new", headers=h, json={"team_alias": f"burst-{RUN}", "metadata": {"spend_logs_metadata": {"team_tag": "from-team"}, "allowed_passthrough_routes": ["/pt-chat"]}, "object_permission": {"mcp_servers": ["rig-mcp-srv"]}})
    tid = r.json()["team_id"]
    r = await c.post(f"http://127.0.0.1:{PORT[side]}/key/generate", headers=h, json={"team_id": tid, "metadata": {"spend_logs_metadata": {"key_tag": "from-key"}, "allowed_passthrough_routes": ["/pt-chat"]}, "object_permission": {"mcp_servers": ["rig-mcp-srv"]}})
    return r.json()["key"]


def tp():
    t = secrets.token_hex(16)
    return t, f"00-{t}-{secrets.token_hex(8)}-01"


async def one(c, side, key, kind, i, sess=None):
    tag = f"burst-{RUN}-{kind}-{i}"
    if kind.startswith("block"):
        tag = "block-" + tag
    t, tpv = tp()
    base = f"http://127.0.0.1:{PORT[side]}"
    h = {"Authorization": f"Bearer {key}", "traceparent": tpv}
    body = {"model": "gpt-real", "messages": [{"role": "user", "content": f"Reply ok. ref {tag}."}], "max_tokens": 5, "metadata": {"spend_logs_metadata": {"caller_tag": tag}}}
    t0 = time.time()
    try:
        if kind in ("chat", "block"):
            r = await c.post(base + "/v1/chat/completions", headers=h, json=body)
            st = r.status_code
        elif kind == "stream":
            body["stream"] = True
            r = await c.post(base + "/v1/chat/completions", headers=h, json=body)
            st = r.status_code
        elif kind == "pt":
            h["x-litellm-spend-logs-metadata"] = json.dumps({"caller_tag": tag, "gr_decision": "forged"})
            body.pop("metadata"); body["model"] = "gpt-4o-mini"
            r = await c.post(base + "/pt-chat", headers=h, json=body)
            st = r.status_code
        elif kind == "mcp":
            sid, hh = sess
            hh = dict(hh); hh["traceparent"] = tpv; hh["x-litellm-spend-logs-metadata"] = json.dumps({"caller_tag": tag, "gr_decision": "forged"})
            r = await c.post(base + "/mcp/", headers=hh, json={"jsonrpc": "2.0", "id": i + 10, "method": "tools/call", "params": {"name": "rig_mcp-echo", "arguments": {"text": tag}}})
            st = r.status_code
    except Exception as e:
        st = f"exc {type(e).__name__}"
    return {"kind": kind, "tag": tag, "trace": t, "status": st, "secs": round(time.time() - t0, 2)}


async def mcp_sess(c, side, key):
    base = f"http://127.0.0.1:{PORT[side]}"
    h = {"Authorization": f"Bearer {key}", "Accept": "application/json, text/event-stream", "content-type": "application/json", "x-mcp-servers": "rig_mcp"}
    r = await c.post(base + "/mcp/", headers=h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "burst", "version": "1"}}})
    sid = r.headers.get("mcp-session-id")
    if sid:
        h["mcp-session-id"] = sid
    await c.post(base + "/mcp/", headers=h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return sid, h


async def side_run(side):
    async with httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=200)) as c:
        key = await setup(c, side)
        sess = await mcp_sess(c, side, key)
        jobs = [one(c, side, key, k, i, sess) for i in range(16) for k in ("chat", "stream")]
        jobs += [one(c, side, key, "mcp", i, sess) for i in range(12)]
        jobs += [one(c, side, key, "pt", i) for i in range(8)]
        jobs += [one(c, side, key, "block", i) for i in range(8)]
        return await asyncio.gather(*jobs)


def spans_for(side, traces):
    sys.argv = [sys.argv[0]]
    want = set(traces)
    out = {}
    for line in open(f"{R}/logs/otlp-{side}.jsonl"):
        try:
            b = json.loads(json.loads(line)["body"])
        except Exception:
            continue
        for rs in b.get("resourceSpans", []):
            for ss in rs.get("scopeSpans", []):
                for sp in ss.get("spans", []):
                    t = sp.get("traceId", "").lower()
                    if t in want:
                        out.setdefault(t, []).append(sp)
    return out


def attrs(sp):
    return {a["key"]: next(iter(a["value"].values())) if a.get("value") else None for a in sp.get("attributes", [])}


async def main():
    results = {}
    for side in ("a", "b"):
        results[side] = await side_run(side)
    await asyncio.sleep(12)
    summary = {}
    for side in ("a", "b"):
        rows = results[side]
        spans = spans_for(side, [r["trace"] for r in rows])
        bad = []
        stamped = 0
        status_counts = {}
        for r in rows:
            status_counts[f"{r['kind']}:{r['status']}"] = status_counts.get(f"{r['kind']}:{r['status']}", 0) + 1
            servers = [sp for sp in spans.get(r["trace"], []) if sp.get("kind") == 2]
            vals = [{k[len(P):]: v for k, v in attrs(sp).items() if k.startswith(P)} for sp in servers]
            vals = [v for v in vals if v]
            listed_elsewhere = [sp["name"] for sp in spans.get(r["trace"], []) if sp.get("kind") != 2 and any(k.startswith(P) for k in attrs(sp))]
            if listed_elsewhere:
                bad.append((r["tag"], "listed on non-server", listed_elsewhere))
            if side == "a":
                if vals:
                    bad.append((r["tag"], "base stamped", vals))
                continue
            if len(vals) != 1:
                bad.append((r["tag"], "server spans with values", len(vals), [sp["name"] for sp in servers]))
                continue
            v = vals[0]
            stamped += 1
            exp_dec = ("block:" if r["kind"] == "block" else "allow:") + (r["tag"] if r["kind"] != "pt" else "")
            if r["kind"] == "pt":
                exp_dec = "allow:"
            if v.get("caller_tag") != r["tag"] or v.get("gr_decision") != exp_dec or v.get("key_tag") != "from-key":
                bad.append((r["tag"], "wrong values", v))
            others = [x for x in json.dumps(v).split('"') if x.startswith("burst-") or x.startswith("block-burst")]
            if any(o not in (r["tag"],) and not o.endswith(r["tag"]) for o in others):
                bad.append((r["tag"], "foreign value", v))
        probe = [json.loads(l) for l in open(f"{R}/logs/probe-{VARIANT}-{side}.jsonl")] if os.path.exists(f"{R}/logs/probe-{VARIANT}-{side}.jsonl") else []
        pids = sorted({p["pid"] for p in probe if RUN in json.dumps(p)})
        summary[side] = {"requests": len(rows), "statuses": status_counts, "stamped_server_spans": stamped, "problems": bad, "probe_worker_pids": pids}
    json.dump({"run": RUN, "results": results, "summary": summary}, open(f"{OUT}/burst.json", "w"), indent=1)
    print(json.dumps(summary, indent=1)[:4000])


asyncio.run(main())
