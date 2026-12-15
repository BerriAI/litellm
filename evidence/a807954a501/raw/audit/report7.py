"""report7.py: writes /Users/yucheng/rigs/lit11969-audit5/audit_report_a807954a501.md (beside the round-3 and round-4
reports) from results/verdicts7.jsonl, results/burst7.json and notes7.md.

One row per cell: base rows (e5256ac4abb) are the before, head rows ran at a807954a501; every leg ran on the VM."""
import json

R = "/Users/yucheng/rigs/lit11969-audit7"
OUT = "/Users/yucheng/rigs/lit11969-audit5/audit_report_a807954a501.md"
rows = [json.loads(line) for line in open(f"{R}/results/verdicts7.jsonl")]
burst = json.load(open(f"{R}/results/burst7.json"))
out, cmds = [], []


def short_id(r):
    rid = r.get("rid") or r.get("call_id") or "-"
    return rid if len(rid) < 48 else rid[:44] + "..."


def dest(r):
    sp, api, lf = r.get("spend") or {}, r.get("spend_api") or {}, r.get("langfuse") or {}
    parts = [f"Jaeger {r['proxy_trace'] or '-'} ({r['jaeger_spans']} spans)"]
    if sp.get("found"):
        tags = [t for t in sp.get("tags") or [] if not t.startswith("User-Agent")]
        parts.append(f"spend row end_user={sp.get('end_user')} team={sp.get('team_id')}" + (f" tags={tags}" if tags else ""))
    else:
        parts.append("no spend row")
    if api:
        parts.append(f"/spend/logs {api.get('status')} rows={api.get('rows')}")
    parts.append(f"Langfuse session={lf.get('sessionId') if lf else '-'}")
    if r.get("mixpanel_user"):
        parts.append(f"Mixpanel user.id={','.join(r['mixpanel_user'])}")
    rel = r.get("relay")
    if rel is not None:
        parts.append(f"upstream baggage={rel.get('baggage') or '[]'} x-pass={rel.get('x_pass_headers') or '[]'} traceparent={','.join(rel.get('traceparent') or []) or '-'}")
        parts.append(f"tracestate={','.join(rel.get('tracestate') or []) or '-'}")
        if rel.get("traceparent_vs_route") is not None:
            parts.append(f"traceparent vs route={','.join(rel['traceparent_vs_route']) or '-'}")
        if rel.get("traceparent_vs_xpass") is not None:
            parts.append(f"traceparent vs x-pass={','.join(rel['traceparent_vs_xpass']) or '-'}")
    if r.get("mcp") is not None:
        m = r["mcp"]
        parts.append(f"MCP upstream baggage header={m.get('baggage_header') or '[]'} _meta keys={[sorted(x) for x in m.get('meta', [])]}")
    if r.get("caller_marked"):
        parts.append(f"caller keys on spans: {','.join(r['caller_marked'])}")
    if r["status"] not in (200, None) and (r.get("body_head") or r.get("err")):
        parts.append("body: " + (r.get("body_head") or r.get("err"))[:160].replace("|", "/"))
    return "; ".join(parts)


def result(r):
    if r["verdict"] == "BEFORE":
        return "before (base)"
    s = r["verdict"]
    if r["verdict"] == "FAIL":
        s += ": " + "; ".join(r["reasons"][:3])
    elif r.get("intended_vs_base_true"):
        s += " (intended vs base: " + r["intended_vs_base_true"][0][:140].replace("|", "/") + ")"
    return s.replace("|", "/")


def table(title, sel):
    out.append(f"\n## {title}\n")
    out.append("| # | side | endpoint | mode | client | scenario | command | response id | destination artifact | result | commit |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sel:
        cmds.append(r["cmd"].replace("$AUD7_VIRTUAL_KEY", "$AUD7_VIRTUAL_KEY"))
        i = len(cmds)
        mode = f"flag={r['flag']}{' stream' if r['stream'] else ''}"
        out.append(f"| {i} | {r['side']} | {r['endpoint']} | {mode} | {r['client']} | {r['scenario']} ({r['name']}) | C{i} | {short_id(r)} | "
                   f"{dest(r).replace('|', '/')} | {result(r)} | {r['sha']} (VM) |")


for flag in ("unset", "false", "true", "cfgtrue"):
    table(f"Relay, MCP and A2A cells, flag {flag}", [r for r in rows if r["flag"] == flag])

out.append("\n## Burst: 140 concurrent relay requests per leg (30 /relay/routebag-same and 30 /relay/routebag-plain with a caller baggage identical to the route's; 15 each on /relay/burst-routetp-same, /relay/burst-routetp-same-plain, /relay/burst-routetpts-same and /relay/burst-routetpts-same-plain with a caller traceparent (and tracestate) identical to the route's; 20 /relay/fwd with the caller's own baggage, traceparent and tracestate)\n")
out.append("| leg | route group | requests | statuses | upstream requests each | upstream baggage | upstream traceparent vs configured | upstream tracestate | caller baggage values upstream | caller traceparent upstream | caller tracestate upstream | requests with caller values on spans | spend rows | Jaeger traces | verdict |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for flag in ("unset", "false", "true", "cfgtrue"):
    for side in ("base", "head"):
        leg = f"{side}-{flag}"
        v = burst["verdict"].get(leg, {}) if side == "head" else {"verdict": "before (base)"}
        for g, s in sorted((burst["summary"].get(leg) or {}).items()):
            out.append(f"| {leg} | {g} | {s['n']} | {s['status']} | {s['upstream_requests']} | {s['baggage']} | {s['traceparent_vs_route'] or '-'} | "
                       f"{s['tracestate']} | {s['caller_values_upstream']} | {s['caller_traceparent_upstream']} | {s['caller_tracestate_upstream']} | "
                       f"{s['caller_marked_spans']} | {s['spend_found']} | {s['jaeger_found']} | {v.get('verdict')} |")
out.append("\nOn the four burst trace routes the configured `traceparent` is byte-identical to the caller's, so its trace id is the caller's and the generic \"caller traceparent upstream\" count equals the request count; the \"upstream traceparent vs configured\" column is the one scored there (`route-configured(exact)` = sent as configured, `proxy-span-in-route-trace` = replaced by the proxy's span in that trace).")
for leg, v in burst["verdict"].items():
    if v["reasons"] or v["intended"]:
        out.append(f"\n- {leg}: {v['verdict']}. " + "; ".join(v["reasons"] + [f"intended: {x}" for x in v["intended"]]))

out.append("\n## Trace context at the upstream: route-configured traceparent / tracestate and x-pass-traceparent cells (scored above; this table is the same data side by side)\n")
out.append("| flag | cell | base traceparent vs configured | head traceparent vs configured | base tracestate | head tracestate | head result |")
out.append("|---|---|---|---|---|---|---|")
TRACE_CELLS = ["relay-routetp-same", "relay-routetp-same-plain", "relay-routetp-diff-plain", "relay-routetpts-same", "relay-routetpts-same-plain",
               "relay-routets-only", "relay-routets-only-plain", "relay-fwd-xpass-tp-same", "relay-fwd-xpass-tp-diff", "relay-plain-xpass-tp-same"]
by = {(r["leg"], r["name"]): r for r in rows}
for flag in ("unset", "false", "true", "cfgtrue"):
    for n in TRACE_CELLS:
        b, h = by.get((f"base-{flag}", n)), by.get((f"head-{flag}", n))
        if not h:
            continue

        def tpv(r):
            rel = (r or {}).get("relay") or {}
            v = rel.get("traceparent_vs_route") if rel.get("traceparent_vs_route") is not None else rel.get("traceparent_vs_xpass")
            if v is None:
                v = [f"generic:{x}" for x in rel.get("traceparent") or []]
            return ", ".join(v) or "(none)"

        def tsv(r):
            return ", ".join(((r or {}).get("relay") or {}).get("tracestate") or []) or "(no request)"
        out.append(f"| {flag} | {n} | {tpv(b)} | {tpv(h)} | {tsv(b)} | {tsv(h)} | {h['verdict']} |")

head = [r for r in rows if r["side"] == "head"]
nfail = sum(r["verdict"] == "FAIL" for r in head) + sum(v["verdict"] == "FAIL" for v in burst["verdict"].values())
verdict = "PASS" if nfail == 0 else "FAIL"
summary = (f"Head a807954a501: {len(head)} cells, PASS {sum(r['verdict'] == 'PASS' for r in head)}, FAIL {sum(r['verdict'] == 'FAIL' for r in head)}; "
           "burst legs: " + ", ".join(k + " " + v["verdict"] for k, v in burst["verdict"].items()) + "; "
           f"base e5256ac4abb: {sum(r['side'] == 'base' for r in rows)} before cells. Every leg ran on the VM.")
with open(OUT, "w") as f:
    f.write(f"{verdict}\n\n# Baggage and trace-context audit round 5, PR #58687 head a807954a501 vs base e5256ac4abb (relay, MCP and A2A cells)\n\n" + summary + "\n")
    f.write("\n".join(out) + "\n")
    try:
        f.write("\n" + open(f"{R}/notes7.md").read())
    except FileNotFoundError:
        pass
    f.write("\n## Commands\n\n" + "\n".join(f"- C{i}: {c}" for i, c in enumerate(cmds, 1)) + "\n")
print(f"{OUT} verdict={verdict} rows={len(rows)} {summary}")
