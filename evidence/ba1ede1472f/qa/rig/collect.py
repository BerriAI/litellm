"""qa87 collector: reads what each end-user surface shows for every sent case of one leg.

usage: collect.py <leg> <proxy port> <tree>
Surfaces: the response (traceresponse), Jaeger's query API (the tracing backend), Langfuse's public API, the proxy's
/spend/logs API, the upstream recorder and MCP server logs (what the upstream received), and the OTLP sink standing in
for Mixpanel. Writes ~/rig-qa87/out/<leg>-observed.jsonl.
"""
import json
import os
import sys
import time
from pathlib import Path

import httpx

LEG, PORT, TREE = sys.argv[1], int(sys.argv[2]), sys.argv[3]
R = Path(os.path.expanduser("~/rig-qa87"))
SVC = f"qa87-{sys.argv[4] if len(sys.argv) > 4 else LEG}"
J = "http://127.0.0.1:24121"
LF = "http://127.0.0.1:24150"
MK = (R / "keys" / f"{TREE}.mk").read_text().strip()
sec = dict(l.strip().split("=", 1) for l in (R / "secrets.env").read_text().splitlines() if "=" in l)
LFAUTH = (sec["LF_PK"], sec["LF_SK"])
CALLER_SPAN = "00f067aa0ba902b7"
WATCH = ("litellm.team.id", "litellm.metadata.user_api_key_alias", "user.id", "session.id", "gen_ai.conversation.id",
         "litellm.api_key.alias", "litellm.key.alias", "qa.tenant", "qa.meta")
_c = httpx.Client(timeout=30)


class _Retrying:
    """GETs retried three times; a surface that stays unreachable reads as unavailable, never as empty."""

    def get(self, url, **kw):
        for attempt in range(3):
            try:
                return _c.get(url, **kw)
            except httpx.TransportError:
                time.sleep(5)
        return httpx.Response(599, json={"unavailable": True})


c = _Retrying()


def jl(path):
    p = R / "logs" / path
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def jtrace(tid):
    if not tid:
        return []
    r = c.get(f"{J}/api/traces/{tid}")
    if r.status_code != 200:
        return []
    out = []
    for t in r.json().get("data") or []:
        procs = t.get("processes", {})
        for s in t["spans"]:
            tags = {x["key"]: x["value"] for x in s.get("tags", [])}
            parent = next((ref for ref in s.get("references", []) if ref.get("refType") == "CHILD_OF"), None)
            out.append({"trace": s["traceID"], "id": s["spanID"], "name": s["operationName"], "kind": tags.get("span.kind"),
                        "parent": parent["spanID"] if parent else None, "parent_trace": parent["traceID"] if parent else None,
                        "links": [(ref["traceID"], ref["spanID"]) for ref in s.get("references", []) if ref.get("refType") == "FOLLOWS_FROM"],
                        "service": procs.get(s["processID"], {}).get("serviceName"),
                        "attrs": {k: tags[k] for k in WATCH if k in tags}, "call_id": tags.get("litellm.call_id")})
    return out


def jsearch_call(call_id):
    if not call_id:
        return []
    r = c.get(f"{J}/api/traces", params={"service": SVC, "tags": json.dumps({"litellm.call_id": call_id}), "limit": 5, "lookback": "2h"})
    tids = {t["traceID"] for t in (r.json().get("data") or [])} if r.status_code == 200 else set()
    return [s for tid in tids for s in jtrace(tid)]


def attr_values(spans, key):
    return sorted({str(s["attrs"][key]) for s in spans if key in s["attrs"]})


def lf_trace(tid):
    if not tid:
        return None
    r = c.get(f"{LF}/api/public/traces/{tid}", auth=LFAUTH)
    if r.status_code != 200:
        return {"status": r.status_code}
    d = r.json()
    return {"status": 200, "sessionId": d.get("sessionId"), "userId": d.get("userId"), "name": d.get("name"),
            "observations": len(d.get("observations") or [])}


def spend(call_id):
    if not call_id:
        return None
    r = c.get(f"http://127.0.0.1:{PORT}/spend/logs", params={"request_id": call_id}, headers={"Authorization": f"Bearer {MK}"})
    if r.status_code != 200:
        return {"status": r.status_code}
    rows = r.json()
    rows = rows if isinstance(rows, list) else rows.get("data", [])
    if not rows:
        return {"status": 200, "rows": 0}
    row = rows[0]
    return {"status": 200, "rows": len(rows), "session_id": row.get("session_id"), "end_user": row.get("end_user"),
            "team_id": row.get("team_id"), "request_tags": row.get("request_tags")}


def main():
    sent = [json.loads(l) for l in (R / "out" / f"{LEG}-sent.jsonl").read_text().splitlines() if l.strip()]
    upstream = jl("upstream.jsonl")
    mcp_up = jl("mcp_upstream.jsonl")
    mix = jl("mixpanel_sink.jsonl")
    out = R / "out" / f"{LEG}-observed.jsonl"
    prev = {}
    if out.exists():
        for l in out.read_text().splitlines():
            if l.strip():
                o = json.loads(l)
                prev[o["case"]] = o
    out.unlink(missing_ok=True)
    for r in sent:
        if "case" not in r or r.get("status") is None and r.get("method") != "WS":
            pass
        tr = r.get("traceresponse")
        tr_trace = tr.split("-")[1] if tr and tr.count("-") == 3 else None
        tr_span = tr.split("-")[2] if tr_trace else None
        spans = jtrace(tr_trace) if tr_trace else []
        relayed_traceresponse = bool(tr_trace and spans == [] and r.get("call_id"))
        if not any(s["service"] == SVC for s in spans):
            spans = jsearch_call(r.get("call_id")) or spans
        own = [s for s in spans if s["service"] == SVC]
        proxy_trace = own[0]["trace"] if own else tr_trace
        caller_spans = jtrace(r.get("caller_trace"))
        srv = (next((s for s in spans if tr_span and s["id"] == tr_span), None)
               or next((s for s in spans if s["kind"] == "server" and s["service"] == SVC and r.get("call_id") and s["call_id"] == r.get("call_id")), None)
               or next((s for s in spans if s["kind"] == "server" and s["service"] == SVC and not s["name"].startswith("tools/call")), None))
        all_spans = spans + [s for s in caller_spans if s not in spans]
        o = {
            "leg": LEG, "case": r["case"], "path": r.get("path"), "status": r.get("status"), "call_id": r.get("call_id"),
            "caller_trace": r.get("caller_trace"), "traceresponse": tr,
            "traceresponse_is_caller_trace": bool(tr_trace and tr_trace == r.get("caller_trace")),
            "proxy_trace": proxy_trace, "traceresponse_names_proxy_trace": bool(tr_trace and tr_trace == proxy_trace), "spans_in_proxy_trace": len([s for s in spans if s["service"] == SVC]),
            "spans_in_caller_trace": len([s for s in caller_spans if s["service"] == SVC]),
            "server_span": (srv["name"], "root" if srv["parent"] is None else ("caller span" if srv["parent"] == CALLER_SPAN or (r.get("caller_trace") and srv["parent_trace"] == r.get("caller_trace")) else srv["parent"])) if srv else None,
            "caller_team_on_spans": sum(1 for s in all_spans if s["attrs"].get("litellm.team.id") == "team-from-caller"),
            "own_team_on_spans": sum(1 for s in all_spans if s["attrs"].get("litellm.team.id") == f"qa87-team-{TREE}"),
            "caller_alias_on_spans": sum(1 for s in all_spans if "alias-from-caller" in (s["attrs"].get("litellm.metadata.user_api_key_alias"), s["attrs"].get("litellm.api_key.alias"), s["attrs"].get("litellm.key.alias"))),
            "user_id_on_spans": attr_values(all_spans, "user.id"),
            "session_on_spans": attr_values(all_spans, "session.id"),
            "conversation_on_spans": attr_values(all_spans, "gen_ai.conversation.id"),
            "tenant_on_spans": attr_values(all_spans, "qa.tenant"),
        }
        mark = r.get("mark")
        ups = [u for u in upstream if mark and u.get("mark") == mark]
        if ups:
            u = ups[0]
            o["upstream"] = {"n": len(ups), "path": u["path"], "traceparent": u["traceparent"], "tracestate": u["tracestate"], "baggage": u["baggage"],
                             "x-b3-traceid": u.get("x-b3-traceid")}
            tp = u["traceparent"][0] if u["traceparent"] else None
            o["upstream_trace"] = ("caller" if tp and r.get("caller_trace") and tp.split("-")[1] == r["caller_trace"] else
                                   "proxy" if tp and proxy_trace and tp.split("-")[1] == proxy_trace else
                                   "other" if tp else "none")
            o["upstream_tp_equals_traceresponse"] = bool(tp and tr and tp == tr)
        if r.get("meta_trace"):
            mu = [u for u in mcp_up if mark and u.get("mark") == mark]
            if mu:
                o["mcp_upstream"] = {"traceparent": mu[0]["traceparent"], "tracestate": mu[0]["tracestate"], "baggage": mu[0]["baggage"], "meta": mu[0]["meta"]}
            meta_spans = jtrace(r["meta_trace"])
            o["spans_in_meta_trace"] = len(meta_spans)
            o["meta_trace_span_names"] = sorted({s["name"] for s in meta_spans})[:6]
            sdk = [s for s in spans if s["name"].startswith("tools/call") and s["kind"] == "server"]
            o["sdk_tools_call_span"] = [(s["name"], "in proxy trace", next((p["name"] for p in spans if p["id"] == s["parent"]), s["parent"])) for s in sdk]
            o["meta_baggage_on_spans"] = sum(1 for s in all_spans + meta_spans if s["attrs"].get("litellm.team.id") == "team-from-meta" or s["attrs"].get("qa.meta"))
        mx = [m for m in mix if r.get("call_id") and m.get("call_id") == r.get("call_id")]
        o["mixpanel_user_ids"] = sorted({m.get("user.id") for m in mx if m.get("user.id") is not None})
        o["mixpanel_spans"] = len(mx)
        if r.get("call_id") and r.get("status") == 200 and r["path"].startswith("/v1/"):
            o["spend"] = spend(r["call_id"])
            if (o["spend"] or {}).get("status") == 599 and prev.get(r["case"], {}).get("spend"):
                o["spend"] = prev[r["case"]]["spend"]
        if r["case"] in ("chat", "langfuse_named", "sdk_openai_chat", "chat_session_header", "messages"):
            o["langfuse_proxy_trace"] = lf_trace(proxy_trace)
            o["langfuse_caller_trace"] = lf_trace(r.get("caller_trace"))
            if r.get("named_trace"):
                o["named_trace"] = r["named_trace"]
                o["langfuse_named_trace"] = lf_trace(r["named_trace"])
        with out.open("a") as f:
            f.write(json.dumps(o) + "\n")
    print(f"{LEG}: {len(sent)} cases collected -> {out}")


if __name__ == "__main__":
    main()
