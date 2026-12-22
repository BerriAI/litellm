"""Compare base and head traces case by case: span names, server span attribute keys, listed values."""
import glob
import json
import os
import sys

base_dir, head_dir = sys.argv[1], sys.argv[2]


def shape(path):
    data = json.load(open(path)).get("data") or []
    spans = data[0]["spans"] if data else []
    names = sorted(s["operationName"] for s in spans)
    server = [s for s in spans if any(t["key"] == "span.kind" and t["value"] == "server" for t in s["tags"])]
    skeys = sorted({t["key"] for s in server for t in s["tags"]})
    listed = sorted({t["key"] for s in spans for t in s["tags"] if t["key"].startswith("litellm.metadata.spend_logs_metadata.")})
    return names, skeys, listed


rows = []
for bpath in sorted(glob.glob(os.path.join(base_dir, "trace-*.json"))):
    case = os.path.basename(bpath)[6:-5]
    hpath = os.path.join(head_dir, os.path.basename(bpath))
    if not os.path.exists(hpath):
        rows.append((case, "missing on head"))
        continue
    bn, bk, bl = shape(bpath)
    hn, hk, hl = shape(hpath)
    diffs = []
    if bn != hn:
        diffs.append(f"span names base-only={sorted(set(bn)-set(hn)) or [x for x in bn if bn.count(x)!=hn.count(x)]} head-only={sorted(set(hn)-set(bn))}")
    if bk != hk:
        diffs.append(f"server keys base-only={sorted(set(bk)-set(hk))} head-only={sorted(set(hk)-set(bk))}")
    if bl or hl:
        diffs.append(f"listed base={bl} head={hl}")
    rows.append((case, "; ".join(diffs) or f"same ({len(bn)} spans, {len(bk)} server span keys, no listed values)"))
for case, verdict in rows:
    print(f"{case}: {verdict}")
