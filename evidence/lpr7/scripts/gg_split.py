"""What the generic guardrail API endpoint received per scenario, side and call (primary or shadow).

usage: gg_split.py <out/cell-dir>. Calls are attributed through litellm_call_id: the admin callback records each call's
id, key alias and model group. Unattributed calls are listed by the model the guardrail request names.
Writes <dir>/gg-split.json and prints, per scenario, the request_headers the guardrail got for each call.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
CELLW = D.name.replace("-", "")
ALIAS_RE = re.compile(re.escape(CELLW) + r"-([a-z]\d+)$")
PRIMARY = {"gpt-silent-gg", "gpt-silent", "gpt-silent-ak"}


def jl(name):
    p = D / name
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


res = {}
for side in ("base", "head", "prev"):
    if not (D / f"gg-{side}.jsonl").exists():
        continue
    ids = {}
    for e in jl(f"cb-{side}.jsonl"):
        m = ALIAS_RE.search(str(e.get("alias") or ""))
        if m and e.get("call_id"):
            mg = (e.get("seen") or {}).get("model_group")
            if mg or e["call_id"] not in ids:
                ids[e["call_id"]] = (m.group(1), mg)
    per = defaultdict(list)
    for g in jl(f"gg-{side}.jsonl"):
        scen, mg = ids.get(g.get("litellm_call_id"), (None, None))
        role = "?" if mg is None else ("P" if mg in PRIMARY else f"S:{mg}")
        hdr = g.get("request_headers") or {}
        per[scen or f"unattributed:{g.get('model')}"].append({
            "role": role, "input_type": g.get("input_type"), "model": g.get("model"),
            "header_names": sorted(hdr), "x-tenant-id": hdr.get("x-tenant-id", "<absent>"),
            "x-litellm-disable-callbacks": hdr.get("x-litellm-disable-callbacks", "<absent>"),
            "user-agent": "present" if "user-agent" in hdr else "<absent>"})
    res[side] = per
(D / "gg-split.json").write_text(json.dumps(res, indent=1, sort_keys=True))
for scen in sorted(set().union(*[set(v) for v in res.values()])):
    print(f"== {scen}")
    for side, per in res.items():
        for c in sorted(per.get(scen, []), key=lambda c: (c["role"], c["input_type"] or "")):
            print(f"   {side:4s} {c['role']:18s} {c['input_type']:8s} tenant={c['x-tenant-id']:10s} dcb={c['x-litellm-disable-callbacks']:12s} ua={c['user-agent']:8s} n_headers={len(c['header_names'])}")
