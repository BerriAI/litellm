"""Outbound provider wire for all three recorders (OpenAI, Anthropic, Gemini), base vs head, per scenario and target.

usage: wirediff6.py <out/cell-dir> [scen,...]

Groups each recorded request by (scenario tag, recorder, model or path model), compares count, path, header names and
values, and the parsed body. Also scans every recorded request for litellm-internal names that must never reach a
provider (litellm_disabled_callbacks, x-litellm-disable-callbacks, no-log, litellm_metadata). Writes
<dir>/wirediff6.txt.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else None
CELLW = D.name.replace("-", "")
VOLATILE = {"x-stainless-retry-count", "x-stainless-read-timeout", "x-stainless-async", "user-agent", "x-goog-api-client"}
INTERNAL = re.compile(r"litellm_disabled_callbacks|x-litellm-disable-callbacks|\"no-log\"|litellm_metadata", re.IGNORECASE)
SIDES = [s for s in ("base", "head", "prev") if (D / f"wire-{s}.jsonl").exists()]


def load(side):
    per = defaultdict(list)
    hits = []
    for rec in ("wire", "awire", "gwire"):
        p = D / f"{rec}-{side}.jsonl"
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
            model = body.get("model") if isinstance(body, dict) and body.get("model") else e.get("path", "").split("?")[0]
            hdr = {k.lower(): v for k, v in (e.get("headers") or {}).items() if k.lower() not in VOLATILE}
            blob = b + json.dumps(hdr)
            for h in INTERNAL.findall(blob):
                hits.append((m.group(1), rec, str(model), h))
            per[(m.group(1), rec, str(model))].append({"method": e.get("method"), "path": e.get("path"), "headers": hdr, "body": body})
    return per, hits


data = {s: load(s) for s in SIDES}
lines = []
for s in SIDES:
    hits = [h for h in data[s][1] if not ONLY or h[0] in ONLY]
    lines.append(f"{s}: internal names in outbound requests: {len(hits)}" + (f" {sorted(set(hits))[:20]}" if hits else ""))
B = data["base"][0]
for other in [s for s in SIDES if s != "base"]:
    H = data[other][0]
    keys = sorted(set(B) | set(H))
    same = 0
    lines.append(f"--- base vs {other}")
    for k in keys:
        if ONLY and k[0] not in ONLY:
            continue
        b, h = B.get(k, []), H.get(k, [])
        if len(b) != len(h):
            lines.append(f"{k}: count base={len(b)} {other}={len(h)}")
            continue
        diff = False
        for i, (x, y) in enumerate(zip(sorted(b, key=json.dumps), sorted(h, key=json.dumps))):
            if x["path"] != y["path"] or x["method"] != y["method"]:
                lines.append(f"{k}[{i}]: path base={x['path']} {other}={y['path']}"); diff = True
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
    lines.append(f"identical (scenario, recorder, target) wire groups base vs {other}: {same} of {len([k for k in keys if not ONLY or k[0] in ONLY])}")
(D / "wirediff6.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
