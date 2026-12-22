"""Per side and scenario: does each shadow's standard_callback_dynamic_params.litellm_disabled_callbacks equal the
primary's list plus the request's x-litellm-disable-callbacks names (as a set)? Only scenarios whose primary saw the
header and whose shadow carries the no-log body marker are judged; others are listed as 'not judged'.
usage: dynparity.py <out/cell-dir> [sides]. Writes <dir>/dynparity-<sides>.txt"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])
SIDES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["head", "prev"]
res = json.loads((D / "dcb-seen.json").read_text())
lines = []
for side in SIDES:
    if side not in res:
        continue
    per = {}
    for k, vals in res[side].items():
        n, role = k.split("|", 1)
        per.setdefault(n, {})[role] = [json.loads(v) for v in vals]
    ok, bad, nj = [], [], []
    for n in sorted(per):
        roles = per[n]
        p = roles.get("P") or []
        shadows = {r: v for r, v in roles.items() if r != "P"}
        if not p or not shadows:
            continue
        hdr = p[0].get("psr.disable")
        if isinstance(hdr, str) and hdr.startswith("<str len="):
            nj.append(n + "(header over 60 chars, the callback keeps only its length)")
            continue
        if not isinstance(hdr, str) or not hdr.strip() or any(s.get("psr_keys") != ["body"] for v in shadows.values() for s in v):
            nj.append(n)
            continue
        want = set(x.strip().lower() for x in (p[0].get("dyn") or [])) | {x.strip().lower() for x in hdr.split(",") if x.strip()}
        got = {r: [set(x.strip().lower() for x in (s.get("dyn") or [])) for s in v] for r, v in shadows.items()}
        if all(g == want for gs in got.values() for g in gs):
            ok.append(n)
        else:
            short = lambda s: sorted(x if len(x) < 40 else f"<str len={len(x)}>" for x in s)
            bad.append(f"  {n}: primary+header={short(want)} shadow={ {r: [short(g) for g in gs] for r, gs in got.items()} }")
    lines.append(f"{side}: {len(ok)} scenarios where every shadow's disable list equals the primary's plus the header; "
                 f"{len(bad)} where it does not; {len(nj)} not judged (no header on the primary, or not a redact-mode no-log shadow)")
    lines += bad
    lines.append(f"  equal: {','.join(ok)}")
    lines.append(f"  not judged: {','.join(nj)}")
out = "\n".join(lines) + "\n"
(D / f"dynparity-{'-'.join(SIDES)}.txt").write_text(out)
print(out)
