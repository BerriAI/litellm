"""Pairs two legs' observed records by case and prints one row per case. usage: compare.py <before leg> <after leg>"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

R = Path(os.path.expanduser("~/rig-qa87/out"))


def load(leg):
    rows = {}
    for l in (R / f"{leg}-observed.jsonl").read_text().splitlines():
        o = json.loads(l)
        rows[o["case"]] = o
    return rows


def parent(o):
    s = o.get("server_span")
    return s[1] if s else "not recorded"


def up(o):
    u = o.get("upstream")
    if not u:
        return "-"
    tp = o.get("upstream_trace")
    if tp == "proxy" and o.get("upstream_tp_equals_traceresponse"):
        tp = "proxy (=traceresponse)"
    if tp == "caller" and u["traceparent"] and u["traceparent"][0].endswith("-00f067aa0ba902b7-01"):
        tp = "caller exact"
    if tp == "other" and u["traceparent"]:
        tp = "other " + u["traceparent"][0].split("-")[1][:8]
    ts = ",".join(u["tracestate"]) or "none"
    bg = ",".join(u["baggage"]) or "none"
    bg = "caller's" if "team-from-caller" in bg or "user-from-caller" in bg else bg
    return f"tp {tp}; ts {ts}; bag {bg}"


def mcp(o):
    m = o.get("mcp_upstream")
    if not m:
        return ""
    tp = m["traceparent"][0] if m["traceparent"] else None
    who = "none" if not tp else ("caller" if o.get("caller_trace") and tp.split("-")[1] == o["caller_trace"] else
                                 "proxy" if o.get("proxy_trace") and tp.split("-")[1] == o["proxy_trace"] else "other")
    bag = ",".join(m["baggage"]) or "none"
    bag = "caller's" if "user-from-caller" in bag else bag
    meta = m.get("meta") or {}
    mtp = meta.get("traceparent")
    mwho = "none" if not mtp else ("proxy" if o.get("proxy_trace") and mtp.split("-")[1] == o["proxy_trace"] else
                                   "caller" if o.get("caller_trace") and mtp.split("-")[1] == o["caller_trace"] else "other")
    mbag = meta.get("baggage") or ""
    return (f" | MCP server http tp {who}, ts {','.join(m['tracestate']) or 'none'}, bag {bag}; _meta tp {mwho}, _meta baggage "
            f"{'caller entries' if 'user-from-caller' in mbag or 'team-from-caller' in mbag else ('litellm only' if mbag else 'none')}")


def cell(o):
    if o is None:
        return "missing"
    sdk = o.get("sdk_tools_call_span")
    parts = [str(o.get("status")), f"server {parent(o)}", f"inCaller {o.get('spans_in_caller_trace')}",
             f"tr={'caller' if o.get('traceresponse_is_caller_trace') else ('new' if o.get('traceresponse') else 'none')}"]
    if o.get("upstream"):
        parts.append(up(o))
    if o.get("meta_trace_span_names") is not None:
        parts.append(f"metaTrace {o.get('spans_in_meta_trace')} {o.get('meta_trace_span_names')}; sdk {sdk}; metaBaggageOnSpans {o.get('meta_baggage_on_spans')}")
    parts.append(f"callerTeam {o.get('caller_team_on_spans')} ownTeam {o.get('own_team_on_spans')} callerAlias {o.get('caller_alias_on_spans')}")
    if o.get("user_id_on_spans"):
        parts.append(f"user.id spans {o['user_id_on_spans']}")
    if o.get("session_on_spans") or o.get("conversation_on_spans"):
        parts.append(f"session.id {o.get('session_on_spans')} conv {o.get('conversation_on_spans')}")
    if o.get("mixpanel_user_ids"):
        parts.append(f"mixpanel {o['mixpanel_user_ids']}")
    sp = o.get("spend")
    if sp and sp.get("rows"):
        sess = sp.get("session_id")
        who = ("caller traceparent" if sess == o.get("caller_trace") else "proxy trace" if sess == o.get("proxy_trace") else
               "baggage session" if sess and sess.startswith("sess-") else sess)
        parts.append(f"spend session {who}, end_user {sp.get('end_user')}, team {sp.get('team_id')}, tags {[t for t in (sp.get('request_tags') or []) if t.startswith('tenant')]}")
    for k in ("langfuse_proxy_trace", "langfuse_caller_trace", "langfuse_named_trace"):
        if o.get(k) is not None:
            v = o[k]
            parts.append(f"{k.replace('langfuse_', 'LF ')} {v.get('status')}{' session ' + str(v.get('sessionId')) if v.get('status') == 200 else ''}")
    return "; ".join(parts) + mcp(o)


def main():
    b, a = load(sys.argv[1]), load(sys.argv[2])
    cases = [c for c in list(b) + [c for c in a if c not in b] if not c.startswith("burst_")]
    for c in dict.fromkeys(cases):
        print(f"## {c}\n  before: {cell(b.get(c))}\n  after:  {cell(a.get(c))}")
    for leg, rows in ((sys.argv[1], b), (sys.argv[2], a)):
        burst = [o for c, o in rows.items() if c.startswith("burst_")]
        if burst:
            print(f"## burst {leg}: n={len(burst)} statuses {dict(Counter(o['status'] for o in burst))} server {dict(Counter(parent(o) for o in burst))} "
                  f"spansInCallerTraces {sum(o['spans_in_caller_trace'] for o in burst)} distinctProxyTraces {len({o['proxy_trace'] for o in burst})} "
                  f"callerTeamSpans {sum(o['caller_team_on_spans'] for o in burst)} mixpanel {dict(Counter(tuple(o['mixpanel_user_ids']) for o in burst).most_common(2))}")


if __name__ == "__main__":
    main()
