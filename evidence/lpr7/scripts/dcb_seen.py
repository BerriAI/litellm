"""What each logged call carried for callback disabling, per scenario, side and role (primary or shadow).

usage: dcb_seen.py <out/cell-dir> [scen,...]

Reads the admin callback's async success and failure events and prints, per call: the disable header in
proxy_server_request.headers, the proxy_server_request key set, the top-level litellm_disabled_callbacks kwarg, and
standard_callback_dynamic_params.litellm_disabled_callbacks. Writes <dir>/dcb-seen.json.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else None
CELLW = D.name.replace("-", "")
ALIAS_RE = re.compile(re.escape(CELLW) + r"-([a-z]\d+[a-z]*)")
PRIMARY = {"gpt-silent", "gpt-silent2", "claude-silent", "gpt-silent-bad", "gpt-silent-slow", "gpt-mini", "claude-haiku",
           "slow-silent", "gpt-silent-gg", "claude-silent-c", "gpt-silent-gem"}
SIDES = [s for s in ("base", "head", "prev") if (D / f"cb-{s}.jsonl").exists()]

res = {}
for side in SIDES:
    per = defaultdict(set)
    for line in (D / f"cb-{side}.jsonl").read_text().splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("hook") not in ("async_log_success_event", "async_log_failure_event"):
            continue
        m = ALIAS_RE.search(str(e.get("alias") or ""))
        if not m:
            continue
        seen = e.get("seen") or {}
        mg = seen.get("model_group")
        role = "P" if mg in PRIMARY else f"S:{mg}"
        per[(m.group(1), role)].add(json.dumps({
            "hook": "fail" if "failure" in e["hook"] else "ok",
            "psr.disable": (seen.get("psr") or {}).get("disable"),
            "psr_keys": seen.get("psr_keys"),
            "kwarg": seen.get("kwargs.litellm_disabled_callbacks"),
            "dyn": seen.get("dyn.litellm_disabled_callbacks"),
        }, sort_keys=True))
    res[side] = {f"{n}|{r}": sorted(v) for (n, r), v in per.items()}
(D / "dcb-seen.json").write_text(json.dumps(res, indent=1, sort_keys=True))
for k in sorted(set().union(*[set(res[s]) for s in SIDES])):
    n = k.split("|", 1)[0]
    if ONLY and n not in ONLY:
        continue
    print(f"== {k}")
    for s in SIDES:
        for v in res[s].get(k, []):
            print(f"   {s:4s} {v}")
