"""Where a scenario's PRM marker lands, as JSON paths, per side and destination (sink payloads, admin callback
records, spend rows). usage: markpaths.py <out/cell-dir> <scen,...>. Prints paths present on one side and not the other
(head vs prev, and head vs base), with list indices collapsed to [].
"""
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1])
SCENS = sys.argv[2].split(",")
CELLW = D.name.replace("-", "")


def walk(o, path, out, mark):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{path}.{k}", out, mark)
    elif isinstance(o, list):
        for v in o:
            walk(v, f"{path}[]", out, mark)
    elif isinstance(o, str):
        if mark in o:
            kind = "exact" if o == mark else "embedded"
            out.add(f"{path} ({kind})")
            if o.strip().startswith(("{", "[")):
                try:
                    walk(json.loads(o), path + "<json>", out, mark)
                except Exception:
                    pass


def paths(side, scen):
    mark = f"PRM_{scen}{CELLW}_END"
    res = {}
    for name, loader in (("sink", lambda: [json.loads(l) for l in (D / f"sink-{side}.jsonl").read_text().splitlines()]),
                         ("cb", lambda: [json.loads(l) for l in (D / f"cb-{side}.jsonl").read_text().splitlines()]),
                         ("spend", lambda: json.loads((D / f"collected-{side}.json").read_text()).get("spend", []))):
        out = set()
        try:
            for rec in loader():
                walk(rec, "", out, mark)
        except FileNotFoundError:
            continue
        res[name] = out
    return res


for scen in SCENS:
    got = {s: paths(s, scen) for s in ("base", "prev", "head") if (D / f"cb-{s}.jsonl").exists()}
    print(f"== {scen}")
    for other in ("prev", "base"):
        if other not in got or "head" not in got:
            continue
        for dest in ("sink", "cb", "spend"):
            a, b = got[other].get(dest, set()), got["head"].get(dest, set())
            for p in sorted(b - a):
                print(f"   head-only vs {other} [{dest}] {p}")
            for p in sorted(a - b):
                print(f"   {other}-only vs head [{dest}] {p}")
