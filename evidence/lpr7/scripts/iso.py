"""Per side, scenario and role (P primary, S shadow): how many logged events carried each
standard_callback_dynamic_params.litellm_disabled_callbacks value. usage: iso.py <out/cell-dir> [scen-prefix,...]
Writes <dir>/iso.txt."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(sys.argv[1])
ONLY = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else ()
CELLW = D.name.replace("-", "")
ALIAS_RE = re.compile(re.escape(CELLW) + r"-([a-z0-9]+)$")
PRIMARY = {"gpt-silent", "gpt-silent2", "claude-silent", "gpt-silent-bad", "gpt-silent-slow", "gpt-mini", "claude-haiku",
           "slow-silent", "gpt-silent-gg", "claude-silent-c", "gpt-silent-gem", "gpt-silent-ak"}
lines = []
for side in [s for s in ("base", "head", "prev") if (D / f"cb-{s}.jsonl").exists()]:
    per = defaultdict(Counter)
    for line in (D / f"cb-{side}.jsonl").read_text().splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("hook") not in ("async_log_success_event", "async_log_failure_event"):
            continue
        m = ALIAS_RE.search(str(e.get("alias") or ""))
        if not m or (ONLY and not m.group(1).startswith(ONLY)):
            continue
        mg = (e.get("seen") or {}).get("model_group")
        r = ("P" if mg in PRIMARY else "S") + ("/fail" if "failure" in e["hook"] else "")
        per[(m.group(1), r)][json.dumps((e.get("seen") or {}).get("dyn.litellm_disabled_callbacks"))] += 1
    lines.append(f"{side}: standard_callback_dynamic_params.litellm_disabled_callbacks per scenario and role")
    for k in sorted(per):
        lines.append(f"   {k} {dict(per[k])}")
(D / "iso.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
