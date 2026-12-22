"""hidden_params as the admin callback saw it (litellm_params.metadata / litellm_metadata hidden_params, and the
standard logging payload's hidden_params), per scenario and side (base, prev = 5060c7f39d0, head = e1b491a9e87).

usage: hp.py <out/cell-dir>. Values are the callback's safe projection (scalars, container types; credential-like keys
withheld). Prints, per scenario: which keys read redacted-by-litellm on each side, the five keys e1b491a9e87 keeps, and
whether the projection's key set and value types equal the header twin's. Writes <dir>/hp.json.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
CELLW = D.name.replace("-", "")
ALIAS_RE = re.compile(re.escape(CELLW) + r"-([a-z]\d+)$")
FIVE = ("custom_llm_provider", "provider_response_model", "litellm_call_id", "_response_ms", "callback_duration_ms")
R = "redacted-by-litellm"
TWINS = {"s02": "s05", "s03": "s20", "s06": "s21", "s07": None, "s08": "s22", "s09": "s23", "s10": "s24", "s11": "s13",
         "s14": "s26", "s17": "s25", "s46": "s47", "i01": "i02", "e01": "e02", "s48": "s49", "e04": "e05"}
HOOKS = ("async_log_success_event", "async_log_failure_event", "log_success_event", "log_failure_event")


def load(side):
    per = defaultdict(list)
    p = D / f"cb-{side}.jsonl"
    for line in (p.read_text().splitlines() if p.exists() else []):
        e = json.loads(line)
        m = ALIAS_RE.search(str(e.get("alias") or ""))
        if not m or e.get("hook") not in HOOKS:
            continue
        seen = e.get("seen") or {}
        per[m.group(1)].append({"hook": e["hook"], "mg": seen.get("model_group"), "hp": seen.get("hp_metadata"),
                                "hpl": seen.get("hp_litellm_metadata"), "slo": seen.get("hp_slo")})
    return per


def shape(hp):
    if not isinstance(hp, dict):
        return hp
    return {k: ("R" if v == R else type(v).__name__ if not (isinstance(v, str) and v.startswith("<")) else v.split(" ")[0] + ">")
            for k, v in hp.items()}


sides = {s: load(s) for s in ("base", "prev", "head") if (D / f"cb-{s}.jsonl").exists()}
res = {}
names = sorted(set().union(*[set(v) for v in sides.values()]))
for n in names:
    row = {}
    for s, per in sides.items():
        evs = [e for e in per.get(n, []) if e["hook"].startswith("async")] or per.get(n, [])
        row[s] = [{"hook": e["hook"], "mg": e["mg"],
                   "md_redacted": sorted(k for k, v in (e["hp"] or {}).items() if v == R) if isinstance(e["hp"], dict) else e["hp"],
                   "lmd_redacted": sorted(k for k, v in (e["hpl"] or {}).items() if v == R) if isinstance(e["hpl"], dict) else e["hpl"],
                   "five": {k: (e["hp"] or {}).get(k, "<absent>") if isinstance(e["hp"], dict) else None for k in FIVE},
                   "five_lmd": {k: (e["hpl"] or {}).get(k, "<absent>") if isinstance(e["hpl"], dict) else None for k in FIVE},
                   "shape": shape(e["hp"]), "shape_lmd": shape(e["hpl"]), "slo_shape": shape(e["slo"])} for e in evs]
    res[n] = row
(D / "hp.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))

for n in names:
    print(f"== {n}")
    for s in sides:
        for ev in res[n].get(s, []):
            five = {k: (v if not isinstance(v, str) or len(v) < 40 else v[:12] + "...") for k, v in ev["five"].items() if v != "<absent>"}
            print(f"   {s:4s} {ev['hook'][:22]:22s} mg={ev['mg']}  md.redacted={ev['md_redacted']}  lmd.redacted={ev['lmd_redacted']}")
            print(f"        five(md)={five}")
    twin = TWINS.get(n)
    if twin and twin in res:
        for s in sides:
            a = [(e["mg"], e["shape"], e["shape_lmd"]) for e in res[n].get(s, [])]
            b = [(e["mg"], e["shape"], e["shape_lmd"]) for e in res[twin].get(s, [])]
            if a and b:
                def keyset(x):
                    return sorted((str(mg), repr(sorted((sh or {}).items())) if isinstance(sh, dict) else repr(sh)) for mg, sh, _ in x)
                same = keyset(a) == keyset(b)
                print(f"   {s}: no-log shape == twin {twin} shape: {same}")
                if not same:
                    for (mg, sa, _), (_, sb, _) in zip(sorted(a, key=str), sorted(b, key=str)):
                        if isinstance(sa, dict) and isinstance(sb, dict):
                            dk = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
                            print(f"      {mg}: differing keys (no-log vs twin): " + ", ".join(f"{k}={sa.get(k)}/{sb.get(k)}" for k in dk))

# head vs prev: per scenario and model group, the keys whose redaction state or value type differs
if "prev" in sides and "head" in sides:
    print("\n#### head vs prev (5060c7f39d0) shape diff, metadata.hidden_params / litellm_metadata.hidden_params / slo.hidden_params")
    for n in names:
        a = {(e["mg"], e["hook"]): e for e in res[n].get("prev", [])}
        b = {(e["mg"], e["hook"]): e for e in res[n].get("head", [])}
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                print(f"   {n} {k}: only on {'head' if k in b else 'prev'}")
                continue
            for fld in ("shape", "shape_lmd", "slo_shape"):
                sa, sb = a[k][fld], b[k][fld]
                if isinstance(sa, dict) and isinstance(sb, dict):
                    dk = sorted(x for x in set(sa) | set(sb) if sa.get(x) != sb.get(x))
                    if dk:
                        print(f"   {n} {k[0]} {fld}: " + ", ".join(f"{x}={sa.get(x)}->{sb.get(x)}" for x in dk))
                elif sa != sb:
                    print(f"   {n} {k[0]} {fld}: {sa!r} -> {sb!r}")
