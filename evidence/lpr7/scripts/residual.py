"""Residual base-vs-head differences of one compare.json after dropping answer-text variance.

Drops: the `slo.response` preview (holds the response id and model answer) from callback `seen`, every
*_resp_paths entry (whether the model's answer happened to spell the response marker), and call ids/timing.
Prints every remaining difference per scenario. usage: residual.py <out/cell-dir> [scenario ...]
"""
import json
import sys
from pathlib import Path

d = json.load(open(Path(sys.argv[1]) / "compare.json"))
only = set(sys.argv[2:])
clean = []
for n, v in d.items():
    if n.startswith("_") or (only and n not in only):
        continue
    rest = {}
    for k, x in v["diffs"].items():
        if k.endswith("_resp_paths"):
            continue
        if k.endswith("_seen"):
            b, h = x["base"] or {}, x["head"] or {}
            dd = {kk: (b.get(kk), h.get(kk)) for kk in set(b) | set(h) if kk != "slo.response" and b.get(kk) != h.get(kk)}
            if dd:
                rest[k] = dd
            continue
        rest[k] = x
    if rest:
        print("==", n)
        for k, x in rest.items():
            print("  ", k, json.dumps(x, default=str)[:1500])
    else:
        clean.append(n)
print("no residual difference:", len(clean), " ".join(clean))
