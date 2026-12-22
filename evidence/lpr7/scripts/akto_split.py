"""What the real Akto tenant received per scenario, side and call (primary or shadow), from the Akto recorder.

usage: akto_split.py <out/cell-dir>. A call is the primary when the scanned model is openai/gpt-4.1-mini and the shadow
when it is openai/gpt-4o-mini. Prints the requestHeaders names Akto got, x-tenant-id and the disable header, and the
base vs head comparison of the header name sets. Writes <dir>/akto-split.json.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
CELLW = D.name.replace("-", "")
SIDES = [s for s in ("base", "head", "prev") if (D / f"akwire-{s}.jsonl").exists()]
VOL = {"host", "content-length", "x-litellm-call-id", "x-akto-message-id", "x-akto-session-id"}

res = {}
for side in SIDES:
    per = defaultdict(list)
    for line in (D / f"akwire-{side}.jsonl").read_text().splitlines():
        e = json.loads(line)
        try:
            b = json.loads(e["body"])
        except Exception:
            continue
        tag = json.loads(b.get("tag") or "{}") if isinstance(b.get("tag"), str) else (b.get("tag") or {})
        m = re.search(re.escape(CELLW) + r"-([a-z]\d+)", str(tag.get("key_alias")))
        payload = str(b.get("requestPayload"))
        role = "S" if "gpt-4o-mini" in payload else ("P" if "gpt-4.1-mini" in payload else "?")
        rh = json.loads(b.get("requestHeaders") or "{}")
        per[m.group(1) if m else "?"].append({
            "role": role, "path": b.get("path"), "query": e["path"].split("?", 1)[-1],
            "header_names": sorted(k for k in rh if k not in VOL),
            "x-tenant-id": rh.get("x-tenant-id", "<absent>"),
            "dcb": rh.get("x-litellm-disable-callbacks", "<absent>"),
            "authorization_forwarded": any("authorization" in k or "api-key" in k for k in rh),
        })
    res[side] = per
(D / "akto-split.json").write_text(json.dumps(res, indent=1, sort_keys=True))
same = diff = 0
for scen in sorted(set().union(*[set(res[s]) for s in SIDES])):
    print(f"== {scen}")
    for s in SIDES:
        for c in sorted(res[s].get(scen, []), key=lambda c: (c["role"], c["query"])):
            print(f"   {s:4s} {c['role']} {c['query'][:60]:60s} tenant={c['x-tenant-id']:10s} dcb={c['dcb']:12s} n_headers={len(c['header_names'])} auth_fwd={c['authorization_forwarded']}")
    key = lambda s: sorted((c["role"], c["query"], tuple(c["header_names"]), c["x-tenant-id"], c["dcb"]) for c in res[s].get(scen, []))
    if key("base") == key("head"):
        same += 1
    else:
        diff += 1
        print("   <-- head differs from base")
print(f"Akto request header sets identical base vs head: {same} scenarios, differing: {diff}")
