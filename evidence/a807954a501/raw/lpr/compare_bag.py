"""compare_bag.py <ref.json> <other.json> [...]

Normalizes each drive_bag cell into the whole observable (status, upstream wire, every span of the proxy and caller
traces with its baggage-relevant attributes, the probe's per-hook Baggage, the spend row) and prints the per-cell
symmetric difference of every other side against the reference. Then checks the flag-on invariants on any side whose
label contains "on" or "yaml": no caller-supplied value anywhere, LiteLLM's own Baggage on every post-auth span and hook."""
import json
import re
import sys
from collections import Counter

CALLER_VALUES = {"caller-team", "caller-alias", "caller-hash", "caller-model", "from-caller", "caller-uid", "caller-user",
                 "caller-user2", "one", "two", "from-meta", "meta-user", "café x", "✓user", "caf%C3%A9%20x"}
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def load(path):
    r = json.load(open(path))
    return r["label"], r


def norm_val(k, v, label, team_id):
    v = str(v)
    if v == team_id:
        return "<team>"
    if HEX64.match(v):
        return "<hash>"
    if UUID.match(v):
        return "<uuid>"
    if v.startswith("lpr-bag-"):
        return "<keyalias>"
    if v.startswith("lpr-team-"):
        return "<teamalias>"
    if k == "litellm.metadata.requester_ip_address":
        return "<ip>"
    return v


def is_caller_value(k, v):
    s = str(v)
    return s in CALLER_VALUES or (k.startswith("lpr.") and k != "lpr.long") or k == "lpr.long" or s.startswith("conc") \
        or k in ("litellm.metadata.lpr_a", "litellm.metadata.lpr_b", "litellm.metadata.lpr_meta") or k.startswith("lpr.m")


def tp_rel(value, cell, ptid):
    if not value:
        return "absent"
    parts = value.split("-")
    if len(parts) != 4:
        return f"verbatim:{value[:30]}"
    t = parts[1]
    rel = "caller" if t == (cell.get("caller") or {}).get("trace") else "proxy" if t == ptid else "other"
    return f"{rel}/{parts[3]}"


def observe(cell, label, team_id):
    tr = cell.get("traceresponse")
    ptid = tr.split("-")[1] if tr and tr.count("-") == 3 else None
    ctid = (cell.get("caller") or {}).get("trace")
    spans = []
    db_spans = set()
    for s in (cell.get("proxy_spans") or []) + (cell.get("caller_spans") or []):
        w = tuple(sorted((k, norm_val(k, v, label, team_id)) for k, v in s["watched"].items()))
        trel = "caller" if s["trace"] == ctid else "proxy" if s["trace"] == ptid else "other"
        if s["name"].startswith("postgres."):
            db_spans.add((s["kind"], trel, tuple(kv for kv in w if kv[0] not in (
                "litellm.metadata.table_name", "litellm.metadata.db_operation"))))
            continue
        spans.append((s["name"], s["kind"], trel, w))
    ups = []
    for u in cell.get("upstream") or []:
        ts = re.sub(r"[0-9a-f]{12,}", "<id>", u.get("tracestate") or "") or None
        ups.append((u["dest"], u["path"], tp_rel(u.get("traceparent"), cell, ptid), ts,
                    re.sub(r"lpr-(team|bag)-[A-Za-z0-9-]+", r"<\1alias>", re.sub(r"[0-9a-f]{16,}", "<id>", (u.get("baggage") or "").replace(team_id or "<none>", "<team>")))[:200], tuple(k for k in u.get("header_keys", []) if k not in
                                                          ("content-length", "x-stainless-retry-count", "date"))))
    hooks = sorted((e["event"], tuple(sorted((k, norm_val(k, v, label, team_id)) for k, v in e["baggage"].items())))
                   for e in cell.get("hook_events") or [])
    srv = sorted({(s[0], s[2]) for s in spans if s[1] == "server"})
    return {
        "status": cell.get("status"),
        "server_span_trace": srv,
        "span_multiset": Counter(spans),
        "db_span_attr_sets": sorted(db_spans, key=str),
        "upstream": Counter(ups),
        "hooks": Counter(hooks),
        "spend": cell.get("spend_row"),
        "extra": {k: cell.get(k) for k in ("chunks", "finish", "first_events", "disconnected") if k in cell},
    }


def diff_counter(a, b):
    return {"only_ref": sorted((a - b).elements(), key=str)[:40], "only_other": sorted((b - a).elements(), key=str)[:40]}


def invariants(label, r):
    team_id = r["setup"].get("team_id")
    problems = []
    for tag, cell in r["cells"].items():
        if tag == "chat_bag_unauth":
            pass
        for s in (cell.get("proxy_spans") or []) + (cell.get("caller_spans") or []):
            for k, v in s["watched"].items():
                if is_caller_value(k, v):
                    problems.append(f"{tag}: span '{s['name']}' carries caller value {k}={str(v)[:40]}")
        for e in cell.get("hook_events") or []:
            for k, v in e["baggage"].items():
                if is_caller_value(k, v):
                    problems.append(f"{tag}: hook {e['event']} sees caller baggage {k}={str(v)[:40]}")
            if tag not in ("chat_bag_master", "chat_bag_unauth") and e["event"] != "sync_log_success":
                own = e["baggage"].get("litellm.team.id")
                if own != team_id:
                    problems.append(f"{tag}: hook {e['event']} lacks LiteLLM team baggage (got {own})")
        for u in cell.get("upstream") or []:
            if u.get("traceparent") and (cell.get("caller") or {}).get("trace", "zz") in u["traceparent"]:
                problems.append(f"{tag}: upstream {u['dest']}{u['path']} got the caller trace {u['traceparent'][:40]}")
    return problems


def main():
    sides = [load(p) for p in sys.argv[1:]]
    ref_label, ref = sides[0]
    print("labels:", [s[0] for s in sides])
    for tag in ref["cells"]:
        robs = observe(ref["cells"][tag], ref_label, ref["setup"].get("team_id"))
        print(f"\n### {tag} [{ref_label}] status={robs['status']} server={robs['server_span_trace']} spend={robs['spend']} {robs['extra']}")
        for label, other in sides[1:]:
            if tag not in other["cells"]:
                print(f"  {label}: MISSING CELL")
                continue
            oobs = observe(other["cells"][tag], label, other["setup"].get("team_id"))
            same = True
            for key in ("status", "server_span_trace", "spend", "extra", "db_span_attr_sets"):
                if key == "spend" and (robs[key] is None or oobs[key] is None):
                    continue
                if robs[key] != oobs[key]:
                    same = False
                    print(f"  DIFF {label} {key}: {robs[key]} -> {oobs[key]}")
            for key in ("span_multiset", "upstream", "hooks"):
                if robs[key] != oobs[key]:
                    same = False
                    print(f"  DIFF {label} {key}: {json.dumps(diff_counter(robs[key], oobs[key]), default=str)[:3000]}")
            if same:
                print(f"  SAME {label}")
    for label, r in sides:
        if "on" in label.split("-")[-1] or "yaml" in label:
            probs = invariants(label, r)
            print(f"\n=== flag-on invariants [{label}]: {len(probs)} problem(s)")
            for p in probs[:80]:
                print("  ", p)


main()
