"""Compare the unset-mode runs of base and head: client outcomes per case, server span names and attribute keys,
and whether any span carries a listed value. usage: compare.py LABEL"""
import collections
import glob
import json
import os
import re
import sys

R = os.path.expanduser("~/rig-qa93c")
label = sys.argv[1]


def outcomes(leg):
    res = {}
    for log in sorted(glob.glob(f"{R}/cases-{leg}-{label}-*.log")):
        case = None
        for line in open(log):
            m = re.match(r"^== (\S+)", line)
            if m and "trace=" in line:
                n = re.match(r"^[cC](\d+)(b?)", m.group(1))
                case = "c%02d%s" % (int(n.group(1)), n.group(2))
                res[case] = []
                continue
            if case is None:
                continue
            if re.match(r"^HTTP \d+", line):
                res[case].append(line.split()[1])
            elif line.startswith('{"isError"') or line.startswith('{"events"') or line.startswith('{"client_error'):
                d = json.loads(line)
                res[case].append("isError=%s" % d.get("isError") if "isError" in d else ("events=" + ",".join(e for e in d.get("events", []) if "." in e)[:80] if "events" in d else "client_error"))
            elif line.startswith('{"id": "chatcmpl') or line.startswith('{"streamed_text"'):
                res[case].append("sdk-ok")
    return res


def traces(leg):
    out = {}
    for f in glob.glob(f"{R}/out-{leg}-{label}/trace-*.json"):
        case = os.path.basename(f)[6:-5]
        data = json.load(open(f)).get("data") or []
        spans = data[0]["spans"] if data else []
        server = sorted(
            (s["operationName"], tuple(sorted(t["key"] for t in s["tags"] if not t["key"].startswith("otel.") and t["key"] not in ("internal.span.format",))))
            for s in spans if any(t["key"] == "span.kind" and t["value"] == "server" for t in s["tags"])
        )
        listed = sum(1 for s in spans for t in s["tags"] if t["key"].startswith("litellm.metadata.spend_logs_metadata."))
        names = collections.Counter(s["operationName"] for s in spans)
        out[case] = {"server": server, "listed": listed, "names": names}
    return out


ob, oh = outcomes("base"), outcomes("head")
tb, th = traces("base"), traces("head")
rows, same_out, same_keys, listed_any = [], 0, 0, 0
for case in sorted(set(tb) | set(th)):
    key = case.split("_")[0]
    out_b, out_h = ob.get(key), oh.get(key)
    b, h = tb.get(case), th.get(case)
    keys_b = {n: k for n, k in b["server"]} if b else {}
    keys_h = {n: k for n, k in h["server"]} if h else {}
    ok_keys = keys_b == keys_h
    ok_out = out_b == out_h
    same_out += ok_out
    same_keys += ok_keys
    listed_any += (b["listed"] if b else 0) + (h["listed"] if h else 0)
    name_diff = {n: (b["names"].get(n, 0), h["names"].get(n, 0)) for n in set(b["names"]) | set(h["names"]) if b["names"].get(n, 0) != h["names"].get(n, 0)} if b and h else "missing"
    rows.append({"case": case, "outcome_base": out_b, "outcome_head": out_h, "outcome_match": ok_out, "server_span_keys_match": ok_keys,
                 "listed_attrs": [b["listed"] if b else None, h["listed"] if h else None], "span_name_count_diffs": name_diff})
    if not ok_keys:
        for n in set(keys_b) | set(keys_h):
            if keys_b.get(n) != keys_h.get(n):
                rows[-1].setdefault("server_key_diff", {})[n] = {"only_base": sorted(set(keys_b.get(n, ())) - set(keys_h.get(n, ()))), "only_head": sorted(set(keys_h.get(n, ())) - set(keys_b.get(n, ())))}
for r in rows:
    print(json.dumps(r))
print(json.dumps({"cases": len(rows), "outcomes_match": same_out, "server_span_keys_match": same_keys, "listed_attributes_on_any_span": listed_any}))
