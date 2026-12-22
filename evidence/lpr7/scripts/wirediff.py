"""Outbound provider wire, base vs head, per scenario and model: request count, header names and values, and the parsed body.

usage: wirediff.py <out/cell-dir> [scen,...]. Volatile headers (x-stainless-retry-count, read-timeout) are dropped.
Credential headers are already redacted by the recorder. Prints only differences; writes <dir>/wirediff.txt.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else None
CELLW = D.name.replace("-", "")
VOLATILE = {"x-stainless-retry-count", "x-stainless-read-timeout", "x-stainless-async", "user-agent"}


def load(side):
    per = defaultdict(list)
    p = D / f"wire-{side}.jsonl"
    for line in (p.read_text().splitlines() if p.exists() else []):
        e = json.loads(line)
        b = e.get("body") or ""
        m = re.search(r"PRM_([a-z]\d+)" + re.escape(CELLW) + "_END", b)
        if not m:
            continue
        try:
            body = json.loads(b)
        except Exception:
            body = b
        model = body.get("model") if isinstance(body, dict) else "?"
        hdr = {k.lower(): v for k, v in (e.get("headers") or {}).items() if k.lower() not in VOLATILE}
        per[(m.group(1), str(model))].append({"method": e.get("method"), "path": e.get("path"), "headers": hdr, "body": body})
    return per


B, H = load("base"), load("head")
lines = []
keys = sorted(set(B) | set(H))
same = 0
for k in keys:
    if ONLY and k[0] not in ONLY:
        continue
    b, h = B.get(k, []), H.get(k, [])
    if len(b) != len(h):
        lines.append(f"{k}: count base={len(b)} head={len(h)}")
        continue
    diff = False
    for i, (x, y) in enumerate(zip(sorted(b, key=json.dumps), sorted(h, key=json.dumps))):
        if x["path"] != y["path"] or x["method"] != y["method"]:
            lines.append(f"{k}[{i}]: path base={x['path']} head={y['path']}"); diff = True
        hk = set(x["headers"]) ^ set(y["headers"])
        if hk:
            lines.append(f"{k}[{i}]: header names only on one side: {sorted(hk)}"); diff = True
        hv = {n for n in set(x["headers"]) & set(y["headers"]) if x["headers"][n] != y["headers"][n]}
        if hv:
            lines.append(f"{k}[{i}]: header values differ: {sorted(hv)}"); diff = True
        if x["body"] != y["body"]:
            xb, yb = x["body"], y["body"]
            if isinstance(xb, dict) and isinstance(yb, dict):
                ks = sorted(n for n in set(xb) | set(yb) if xb.get(n) != yb.get(n))
                lines.append(f"{k}[{i}]: body keys differ: {ks}")
            else:
                lines.append(f"{k}[{i}]: body differs")
            diff = True
    same += not diff
lines.append(f"identical (scenario, model) wire groups: {same} of {len([k for k in keys if not ONLY or k[0] in ONLY])}")
(D / "wirediff.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
