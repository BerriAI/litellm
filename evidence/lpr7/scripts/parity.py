"""Per side, the scenarios whose silent-model shadow logged to a different set of destinations than its primary.

usage: parity.py <out/cell-dir> (after shadow_split.py). Destinations compared: the admin callback, generic_api,
Langfuse, Datadog and Jaeger (OTel). A shadow that failed counts as logged. Rows the split could not attribute to a call ("?") are left out. Writes <dir>/parity.txt.
"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])
res = json.loads((D / "shadow-split.json").read_text())
lines = []
for side in [s for s in ("base", "head", "prev") if s in res]:
    bad = []
    for n, d in sorted(res[side].items()):
        roles = {}
        for dest in ("cb", "generic_api", "langfuse", "datadog", "jaeger"):
            for k in [k for k in d.get(dest, {}) if not k.startswith("?")]:
                r = ("P" if k.startswith("P:") else "S") if dest == "langfuse" else ("P" if k.split("/")[0] == "P" else "S")
                roles.setdefault(r, set()).add(dest)
        if "S" in roles and roles.get("P") != roles["S"]:
            bad.append(f"  {n}: primary={sorted(roles.get('P', []))} shadow={sorted(roles['S'])}")
    lines.append(f"{side}: {len(bad)} scenarios where the shadow's destinations differ from the primary's")
    lines += bad
(D / "parity.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
