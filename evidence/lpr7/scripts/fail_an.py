"""Failure-mode leg analysis: client statuses per alias and side, and the adaptive router's DB rows for the F4
sessions (no-log sessions n0..n11 and plain sessions p0..p11), plus feedback DEBUG line counts per side.

usage: fail_an.py <out/fail5-1w>
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1])
for side in ("base", "head"):
    c = json.loads((D / f"client-{side}.json").read_text())
    print(f"#### {side} client statuses")
    for n, rs in c.items():
        print(f"   {n:14s} {sorted(Counter(str(r.get('status')) for r in rs).items())}")
    t = json.loads((D / f"tables-{side}.json").read_text()) if (D / f"tables-{side}.json").exists() else {}
    rows = t.get("LiteLLM_AdaptiveRouterSession") or []
    kinds = Counter()
    for r in rows:
        m = re.search(r"-fail5-([np])(\d+)$", str(r.get("session_id")))
        if m:
            kinds[m.group(1)] += 1
    sessions = {k: len({r["session_id"] for r in rows if re.search(rf"-fail5-{k}\d+$", str(r.get("session_id")))}) for k in "np"}
    print(f"   adaptive session rows: no-log sessions with a row={sessions['n']}/12, plain sessions with a row={sessions['p']}/12 (rows n={kinds['n']} p={kinds['p']})")
    print(f"   adaptive state: {[(r.get('model_name'), r.get('alpha'), r.get('beta'), r.get('total_samples')) for r in t.get('LiteLLM_AdaptiveRouterState') or []]}")
    log = (D / f"proxy-{side}.log").read_text(errors="replace") if (D / f"proxy-{side}.log").exists() else ""
    print(f"   feedback DEBUG lines: {len(re.findall(r'AdaptiveRouter\[adaptive\]: feedback_target=', log))}; "
          f"'failed to record turn' lines: {log.count('failed to record turn')}; tracebacks: {log.count('Traceback (most recent call last)')}")
