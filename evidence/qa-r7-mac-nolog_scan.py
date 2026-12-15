"""Lists, for every no-log case of a QA proxy's driver outputs, the table columns about the prompt, system instruction,
or answer whose value is not empty or False (so the marker sits on that surface). usage: nolog_scan.py <out file>..."""
import sys

EMPTY = {"[]", "False", "0", "None", "[None]", "0.0", "[{}]", "['None']", "[[]]", "{}", ""}
for path in sys.argv[1:]:
    cols = None; hits = []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("## "):
            cols = None; continue
        if line.startswith("case |"):
            cols = [c.strip() for c in line.split(" | ")]; continue
        if cols and " | " in line:
            vals = [v.strip() for v in line.split(" | ")]
            if len(vals) != len(cols) or "nolog" not in vals[0]:
                continue
            for c, v in zip(cols, vals):
                if any(k in c for k in ("prompt", "answer", "system", "marker")) and "ok" not in c and v not in EMPTY:
                    hits.append(f"{vals[0]}: {c} = {v[:140]}")
    print(f"== {path}: {len(hits)} no-log cells hold a marker")
    for h in hits:
        print("  " + h)
