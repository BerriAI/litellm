"""collect.py <leg>...: reads every destination for each cell a leg sent and writes results/obs-<leg>.jsonl.

Destinations read per cell, keyed by the proxy trace id from the cell's `traceresponse` (or the call id):
  - rec/trace.jsonl: every span the proxy exported to Jaeger and to Langfuse (forwarding recorder, all attributes)
  - Jaeger query API (the destination itself): span count and tags for the trace
  - self-hosted Langfuse public API: the trace's userId, sessionId and every string in it
  - rec/mixpanel.jsonl: the Mixpanel OTLP sink, user.id per span
  - LiteLLM_SpendLogs row (Postgres, by litellm_call_id): session_id, end_user, team_id, user, request_tags
  - rec/openai.jsonl: the upstream OpenAI request (by the cell's nonce): baggage/traceparent headers
  - rec/mcp.jsonl: the MCP server's inbound request for the MCP cell: baggage header and params._meta
Any attribute value holding "from-caller" is a caller baggage value."""
import base64
import json
import os
import re
import subprocess
import sys
import time

import httpx

from mkcfg import ROUTE_TRACE, route_tp, route_ts

R = "/Users/yucheng/rigs/lit11969-audit7"
LEGS = sys.argv[1:]
JQ = httpx.Client(base_url="http://127.0.0.1:16412", timeout=30, trust_env=False)
lf_env = dict(l.strip().split("=", 1) for l in open(f"{R}/lf/.env") if "=" in l)
LF = httpx.Client(base_url="http://127.0.0.1:16490", timeout=30, trust_env=False,
                  headers={"Authorization": "Basic " + base64.b64encode(f"{lf_env['LF_PK']}:{lf_env['LF_SK']}".encode()).decode()})
MARK = "from-caller"
OPERATOR_BAGGAGE = {"aud.route=configured-by-route": "route-configured", "aud.route=identical-to-caller": "route-configured(identical to caller)",
                    "aud.mcp=configured-static": "operator-configured", "aud.mcp=identical-to-caller": "operator-configured(identical to caller)",
                    "aud.a2a=configured-static": "operator-configured", "aud.a2a=identical-to-caller": "operator-configured(identical to caller)"}


def load(path):
    out = []
    try:
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except FileNotFoundError:
        pass
    return out


TRACE = load(f"{R}/rec/trace.jsonl")
MIX = load(f"{R}/rec/mixpanel.jsonl")
OAI = load(f"{R}/rec/openai.jsonl")
MCP = load(f"{R}/rec/mcp.jsonl")
HDR = load(f"{R}/rec/hdr.jsonl")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
by_trace = {}
for r in TRACE:
    by_trace.setdefault(r.get("trace_id"), []).append(r)
mix_by_trace = {}
for r in MIX:
    mix_by_trace.setdefault(r.get("trace_id"), []).append(r)


def cls(v, rec, tk, pt=None):
    if v is None:
        return None
    s = v if isinstance(v, str) else json.dumps(v)
    if MARK in s:
        for k in ("teamalias", "team", "userid", "enduser", "user", "hash", "alias", "model", "provider"):
            if f"{k}-from-caller" in s:
                return f"CALLER:{k}"
        return "CALLER"
    if s == tk["team_id"]:
        return "own-team"
    if s == tk["key_hash"]:
        return "own-hash"
    if s == tk["team_alias"]:
        return "own-team-alias"
    if s == "aud7-own-alias":
        return "own-alias"
    if rec.get("end_user") and s == rec["end_user"]:
        return "end-user"
    if rec.get("session") and s == rec["session"]:
        return "caller-session"
    if rec.get("hdr_session") and s == rec["hdr_session"]:
        return "header-session"
    if rec.get("meta_session") and s == rec["meta_session"]:
        return "metadata-session"
    if rec.get("caller_t") and rec["caller_t"].replace("-", "") in s.replace("-", ""):
        return "caller-trace"
    if pt and pt.replace("-", "") == s.replace("-", ""):
        return "proxy-trace"
    if UUID_RE.match(s):
        return "uuid"
    if HEX32_RE.match(s):
        return "hex32"
    return "other"


def caller_keys(attrs):
    return sorted(k for k, v in attrs.items() if MARK in (v if isinstance(v, str) else json.dumps(v)))


def strings_with_mark(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits += strings_with_mark(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits += strings_with_mark(v, f"{path}[{i}]")
    elif isinstance(obj, str) and MARK in obj:
        hits.append(path)
    return hits


def span_class(name):
    for p in ("postgres.", "redis.", "prisma"):
        if name.startswith(p):
            return p.rstrip(".") + ".*"
    return name


def spend_rows(db):
    q = ("select coalesce(json_agg(json_build_object('call_id', litellm_call_id, 'request_id', request_id, 'call_type', call_type, "
         "'status', status, 'session_id', session_id, 'end_user', end_user, 'team_id', team_id, 'user', \"user\", "
         "'tags', request_tags, 'api_key', api_key, 'metadata', metadata, 'psr', proxy_server_request)), '[]') from \"LiteLLM_SpendLogs\"")
    p = subprocess.run(["docker", "exec", "lit11969-audit7-pg", "psql", "-U", "aud7", "-d", db, "-At", "-c", q], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(p.stdout or "[]")
    except ValueError:
        return []


def langfuse_trace(tid):
    for _ in range(3):
        r = LF.get(f"/api/public/traces/{tid}")
        if r.status_code == 200:
            return r.json()
        time.sleep(2)
    return None


def jaeger_trace(tid, service):
    r = JQ.get(f"/api/traces/{tid}")
    if r.status_code != 200:
        return {"found": False, "spans": 0}
    spans, dup, marked = 0, 0, []
    seen = set()
    for t in r.json().get("data") or []:
        procs = t.get("processes", {})
        for s in t["spans"]:
            if procs.get(s["processID"], {}).get("serviceName") != service:
                continue
            spans += 1
            if s["spanID"] in seen:
                dup += 1
            seen.add(s["spanID"])
            keys = [tg["key"] for tg in s.get("tags", []) if isinstance(tg.get("value"), str) and MARK in tg["value"]]
            if keys:
                marked.append([s["operationName"], sorted(keys)])
    return {"found": spans > 0, "spans": spans, "dup_span_ids": dup, "caller_marked": marked}


SPENDAPI = {}


def collect_leg(leg):
    cells = [c for c in load(f"{R}/results/{leg}.jsonl")]
    tk = json.load(open(f"{os.environ.get('RIG_TK_DIR', R + '/results')}/{leg}-tk.json"))
    db = "aud7_" + "".join(ch if ch.isalnum() else "_" for ch in leg)
    spend = {r["call_id"]: r for r in spend_rows(db) if r.get("call_id")}
    service = f"aud7-{leg}"
    global SPENDAPI
    SPENDAPI = {r["name"]: r for r in load(f"{R}/results/{leg}-spendapi.jsonl")}
    out = []
    for c in cells:
        o = {k: c.get(k) for k in ("leg", "side", "flag", "sha", "phase", "name", "scenario", "client", "endpoint", "stream", "status", "rid", "call_id", "tr", "cmd", "caller_t", "end_user", "session", "baggage_sent", "complete", "err", "body_head", "elapsed", "hdr_session", "meta_session", "xpass", "xpass_value")}
        tr = (c.get("tr") or "").split("-")
        pt = tr[1] if len(tr) == 4 else None
        if pt is None and c.get("call_id"):
            # no traceresponse (e.g. an error before the server span was sampled): find the trace by litellm.call_id
            for r in TRACE:
                if r.get("service") == service and r.get("attrs", {}).get("litellm.call_id") == c["call_id"]:
                    pt = r["trace_id"]
                    break
        o["proxy_trace"] = pt
        o["trace_rel"] = None if pt is None else ("caller" if pt == c.get("caller_t") else "new")
        rows = [r for r in by_trace.get(pt, []) if r.get("service") == service] if pt else []
        jrows = [r for r in rows if r["dest"] == "jaeger"]
        lrows = [r for r in rows if r["dest"] == "langfuse"]
        uniq = {}
        for r in jrows:
            uniq.setdefault(r["span_id"], []).append(r)
        o["rec_jaeger_spans"] = len(uniq)
        o["rec_jaeger_attempts_not_2xx"] = sum(1 for r in jrows if not (200 <= int(r.get("upstream_status") or 0) < 300))
        o["rec_jaeger_span_ids_delivered_2xx"] = sum(1 for sid, rs in uniq.items() if any(200 <= int(x.get("upstream_status") or 0) < 300 for x in rs))
        o["rec_jaeger_span_ids_delivered_twice"] = sum(1 for sid, rs in uniq.items() if sum(1 for x in rs if 200 <= int(x.get("upstream_status") or 0) < 300) > 1)
        sig = {}
        marked = []
        links_to_caller = 0
        for sid, rs in uniq.items():
            r = rs[0]
            a = r["attrs"]
            ck = caller_keys(a)
            if ck:
                marked.append([r["name"], ck])
            if c.get("caller_t") and any(l[0] == c["caller_t"] for l in r.get("links", [])):
                links_to_caller += 1
            k = span_class(r["name"])
            e = sig.setdefault(k, {"n": 0, "caller_keys": set(), "own": set(), "user.id": set(), "session_keys": set(), "parent_caller": False})
            e["n"] += 1
            e["caller_keys"].update(ck)
            for ak, want in (("litellm.team.id", "own-team"), ("litellm.api_key.hash", "own-hash"), ("litellm.team.alias", "own-team-alias"), ("litellm.metadata.user_api_key_alias", "own-alias")):
                if cls(a.get(ak), c, tk) == want:
                    e["own"].add(ak)
            if a.get("gen_ai.request.model") == "aud7-nano":
                e["own"].add("gen_ai.request.model")
            if a.get("litellm.provider.model") == "openai/gpt-5.4-nano":
                e["own"].add("litellm.provider.model")
            if "user.id" in a:
                e["user.id"].add(cls(a.get("user.id"), c, tk))
            e["session_keys"].update(kk for kk, vv in a.items() if c.get("session") and isinstance(vv, str) and c["session"] in vv)
            if c.get("caller_s") and r.get("parent") == c["caller_s"]:
                e["parent_caller"] = True
        conv = {}
        for sid, rs in uniq.items():
            v = rs[0]["attrs"].get("gen_ai.conversation.id")
            if v is not None:
                conv.setdefault(str(cls(v, c, tk, pt)), set()).add(span_class(rs[0]["name"]))
        o["conv_id"] = {k: sorted(v) for k, v in sorted(conv.items())}
        o["span_sig"] = {k: {kk: (sorted(vv) if isinstance(vv, set) else vv) for kk, vv in e.items()} for k, e in sorted(sig.items())}
        o["rec_caller_marked_spans"] = marked
        o["links_to_caller_trace"] = links_to_caller
        if c.get("caller_t") and pt != c.get("caller_t"):
            o["spans_under_caller_trace"] = sum(1 for r in by_trace.get(c["caller_t"], []) if r.get("service") == service)
        o["rec_langfuse_spans"] = len({r["span_id"] for r in lrows})
        o["rec_langfuse_caller_marked"] = [[r["name"], caller_keys(r["attrs"])] for r in lrows if caller_keys(r["attrs"])]
        o["rec_langfuse_user_id"] = sorted({str(cls(r["attrs"].get("user.id"), c, tk)) for r in lrows})
        o["jaeger"] = jaeger_trace(pt, service) if pt else {"found": False, "spans": 0}
        if pt and lrows:
            lt = langfuse_trace(pt)
            o["langfuse"] = None if lt is None else {
                "userId": cls(lt.get("userId"), c, tk), "sessionId": cls(lt.get("sessionId"), c, tk, pt), "environment": lt.get("environment"),
                "observations": len(lt.get("observations") or []), "caller_marked_paths": strings_with_mark(lt)[:12],
                "tags": lt.get("tags")}
        mrows = mix_by_trace.get(pt, []) if pt else []
        o["mixpanel"] = {"spans": len(mrows), "user_id": sorted({str(cls(m["attrs"].get("user.id"), c, tk)) for m in mrows}),
                         "caller_marked": [[m["name"], caller_keys(m["attrs"])] for m in mrows if caller_keys(m["attrs"])]}
        row = spend.get(c.get("call_id"))
        if row is None and c.get("rid"):
            row = next((r for r in spend.values() if r.get("request_id") == c["rid"]), None)
        if row is None:
            o["spend"] = {"found": False}
        else:
            tags = row.get("tags") or []
            o["spend"] = {"found": True, "status": row.get("status"), "call_type": row.get("call_type"),
                          "session_id": cls(row.get("session_id"), c, tk, pt), "end_user": cls(row.get("end_user"), c, tk),
                          "team_id": cls(row.get("team_id"), c, tk), "user": cls(row.get("user"), c, tk) if row.get("user") else "empty",
                          "tags": sorted(t if not (c.get("tenant") and c["tenant"] in t) else t.replace(c["tenant"], "<tenant>") for t in tags),
                          "caller_marked_paths": sorted(set(p.split("[")[0] for p in strings_with_mark({"metadata": row.get("metadata"), "psr": row.get("psr")})))[:20]}
        if c.get("nonce") or c.get("relay_nonce"):
            needle = c.get("relay_nonce") or c.get("nonce")
            ups = [u for u in OAI if needle in u.get("body", "")]
            o["provider"] = {"requests": len(ups),
                             "baggage": [cls(v, c, tk) for u in ups for k, v in u["headers"].items() if k.lower() == "baggage"],
                             "traceparent": [("caller-trace" if c.get("caller_t") and c["caller_t"] in v else ("proxy-trace" if pt and pt in v else "other")) for u in ups for k, v in u["headers"].items() if k.lower() == "traceparent"]}
        api = SPENDAPI.get(c["name"])
        o["spend_api"] = None if api is None else {"status": api.get("api_status"), "rows": api.get("api_rows"),
                                                   "session_id": [cls(v, c, tk, pt) for v in api.get("session_id") or []],
                                                   "end_user": [cls(v, c, tk) for v in api.get("end_user") or []],
                                                   "team_id": [cls(v, c, tk) for v in api.get("team_id") or []]}
        if c.get("relay_nonce"):
            ups = [u for u in HDR if c["relay_nonce"] in u.get("body", "")]

            def is_sent(v):
                for sent in c.get("baggage_sent") or []:
                    m = re.match(r"^(.*)\.\.\.\((\d+) bytes\)$", sent, re.S)
                    if v == sent or (m and v[:120] == m.group(1) and len(v) == int(m.group(2))):
                        return True
                return False

            def bag_cls(v):
                if c.get("xpass_value") and v == c["xpass_value"]:
                    return "x-pass-value" + ("(=caller baggage)" if is_sent(v) else "")
                if v in OPERATOR_BAGGAGE:
                    return OPERATOR_BAGGAGE[v]
                if is_sent(v):
                    return "caller-baggage"
                if MARK in v:
                    return "caller-baggage-part"
                return "other:" + v[:50]

            o["relay"] = {"requests": len(ups), "path": sorted({u["path"] for u in ups}),
                          "baggage": [bag_cls(v) for u in ups for k, v in u["headers"] if k == "baggage"],
                          "caller_values_anywhere": sorted({k for u in ups for k, v in u["headers"] if MARK in v}),
                          "traceparent": [("caller-trace" if c.get("caller_t") and c["caller_t"] in v else ("proxy-trace" if pt and pt in v else "other")) for u in ups for k, v in u["headers"] if k == "traceparent"],
                          "x_pass_headers": sorted({k for u in ups for k, v in u["headers"] if k.startswith("x-pass")}),
                          "credential_headers": sorted({k for u in ups for k, v in u["headers"] if v.startswith("<redacted")})}
            tp_conf, ts_conf = ROUTE_TRACE.get(c.get("endpoint") or "", (False, False))
            cfg_ts = route_ts(leg, c["endpoint"]) if ts_conf else None
            caller_ts = c.get("caller_ts")

            def ts_cls(v):
                if cfg_ts and v == cfg_ts:
                    return "route-configured(exact" + (", identical to caller)" if caller_ts == cfg_ts else ")")
                if c.get("xpass_ts") and v == c["xpass_ts"]:
                    return "x-pass(exact)"
                if caller_ts and v == caller_ts:
                    return "caller(exact)"
                parts = [lbl for lbl, x in (("route-configured", cfg_ts), ("x-pass", c.get("xpass_ts")), ("caller", caller_ts)) if x and x in v]
                return ("members:" + "+".join(parts)) if parts else "other:" + v[:40]
            o["relay"]["tracestate"] = [" , ".join(ts_cls(v) for k, v in u["headers"] if k == "tracestate") or "(none)" for u in ups]
            o["relay"]["caller_tracestate_upstream"] = bool(caller_ts and caller_ts != cfg_ts and any(
                caller_ts in v for u in ups for k, v in u["headers"] if k == "tracestate"))
            if c.get("xpass_tp"):
                xt = c["xpass_tp"]

                def xp_cls(v):
                    if v == xt:
                        return "x-pass(exact)"
                    if pt and pt in v:
                        return "proxy-trace(own span)" if xt.split("-")[1] not in v else "proxy-span-in-x-pass-trace"
                    if xt.split("-")[1] in v:
                        return "x-pass-trace(other span)"
                    if c.get("caller_t") and c["caller_t"] in v:
                        return "caller-trace"
                    return "other"
                o["relay"]["traceparent_vs_xpass"] = [xp_cls(v) for u in ups for k, v in u["headers"] if k == "traceparent"]
            if tp_conf:
                cfg = route_tp(leg, c["endpoint"])

                def tp_cls(v):
                    if v == cfg:
                        return "route-configured(exact)"
                    if pt and pt in v:
                        return "proxy-trace(own span)" if cfg.split("-")[1] not in v else "proxy-span-in-route-trace"
                    if cfg.split("-")[1] in v:
                        return "route-trace(other span)"
                    if c.get("caller_t") and c["caller_t"] in v:
                        return "caller-trace"
                    return "other"
                o["relay"]["traceparent_vs_route"] = [tp_cls(v) for u in ups for k, v in u["headers"] if k == "traceparent"]
                o["relay"]["route_traceparent"] = cfg
                o["relay"]["caller_traceparent_equals_route"] = bool(c.get("caller_t")) and c["caller_t"] == cfg.split("-")[1]
        if c.get("mcp_a") is not None:
            ms = [m for m in MCP if m.get("method") == "tools/call" and (m.get("params") or {}).get("arguments", {}).get("a") == c["mcp_a"]]
            o["mcp"] = {"requests": len(ms),
                        "baggage_header": [OPERATOR_BAGGAGE.get(b) or cls(b, c, tk) for m in ms for b in m.get("baggage", [])],
                        "meta": [{k: (cls(v, c, tk) if k != "baggage" else v) for k, v in ((m.get("params") or {}).get("_meta") or {}).items()} for m in ms]}
        out.append(o)
    with open(f"{R}/results/obs-{leg}.jsonl", "w") as fh:
        for o in out:
            fh.write(json.dumps(o) + "\n")
    print(f"{leg}: {len(out)} cells collected, spend rows {len(spend)}")


for leg in LEGS:
    try:
        collect_leg(leg)
    except Exception:  # noqa: BLE001
        import traceback
        print(f"{leg}: COLLECT FAILED")
        traceback.print_exc()
