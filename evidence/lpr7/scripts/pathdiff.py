"""Key-set diff of what the shadow call handed its loggers, between two sides, per scenario.

usage: pathdiff.py <out/cell-dir> <sideA> <sideB> [scen,...]

Two observables per scenario and role (primary or shadow):
  1. the collapsed JSON path set of the kwargs the admin callback's async success/failure hook received;
  2. the key path set of the generic_api logger's StandardLoggingPayload for that call (from the sink).
Prints the paths only on one side, with how many scenarios show each. OTel bookkeeping paths keyed by
process-local ids (_otel_internal, parent_otel_span._attributes) are dropped as noise. Writes <dir>/pathdiff-<A>-<B>.txt.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(sys.argv[1])
A, B = sys.argv[2], sys.argv[3]
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else None
CELLW = D.name.replace("-", "")
ALIAS_RE = re.compile(re.escape(CELLW) + r"-([a-z]\d+[a-z]*)")
PRIMARY = {"gpt-silent", "gpt-silent2", "claude-silent", "gpt-silent-bad", "gpt-silent-slow", "gpt-mini", "claude-haiku",
           "slow-silent", "gpt-silent-gg", "claude-silent-c", "gpt-silent-gem", "gpt-silent-ak"}


def role(mg):
    return "P" if mg in PRIMARY else "S"


def keypaths(o, p=""):
    out = set()
    if isinstance(o, dict):
        for k, v in o.items():
            q = f"{p}.{k}"
            out.add(q)
            out |= keypaths(v, q)
    elif isinstance(o, list):
        for v in o:
            out |= keypaths(v, p + "[]")
    return out


def cb_paths(side):
    per = defaultdict(set)
    for line in (D / f"cb-{side}.jsonl").read_text().splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("hook") not in ("async_log_success_event", "async_log_failure_event"):
            continue
        m = ALIAS_RE.search(str(e.get("alias") or ""))
        if m:
            per[(m.group(1), role((e.get("seen") or {}).get("model_group")))] |= set(e.get("paths") or [])
    return per


def sink_paths(side):
    per = defaultdict(set)
    p = D / f"sink-{side}.jsonl"
    for line in (p.read_text().splitlines() if p.exists() else []):
        e = json.loads(line)
        if not e["path"].startswith("/log"):
            continue
        body = e["body"]
        items = body if isinstance(body, list) else [body]
        for x in items:
            if not isinstance(x, dict):
                continue
            m = ALIAS_RE.search(str((x.get("metadata") or {}).get("user_api_key_alias") or ""))
            if m:
                per[(m.group(1), role(x.get("model_group")))] |= keypaths(x)
    return per


out = []
for label, fn in (("admin callback kwargs paths", cb_paths), ("generic_api payload key paths", sink_paths)):
    a, b = fn(A), fn(B)
    only_a, only_b = Counter(), Counter()
    for k in set(a) & set(b):
        if ONLY and k[0] not in ONLY:
            continue
        for x in {p for p in a[k] - b[k] if "_otel_internal" not in p and "parent_otel_span._attributes" not in p}:
            only_a[(k[1], x)] += 1
        for x in {p for p in b[k] - a[k] if "_otel_internal" not in p and "parent_otel_span._attributes" not in p}:
            only_b[(k[1], x)] += 1
    out.append(f"== {label}: {len([k for k in set(a) & set(b) if not ONLY or k[0] in ONLY])} (scenario, role) pairs on both sides")
    for (r, x), n in sorted(only_a.items()):
        out.append(f"   only {A:4s} {r} {x}  ({n} scenarios)")
    for (r, x), n in sorted(only_b.items()):
        out.append(f"   only {B:4s} {r} {x}  ({n} scenarios)")
(D / f"pathdiff-{A}-{B}.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
