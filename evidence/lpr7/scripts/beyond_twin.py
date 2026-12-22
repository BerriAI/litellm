"""From twinleak.stdout: list head no-log prompt paths that the header twin does not also hold; usage: beyond_twin.py <out/cell-dir>."""
import ast
import re
import sys
from pathlib import Path

cur = side = None
bad, n = [], 0
for line in open(Path(sys.argv[1]) / "twinleak.stdout"):
    m = re.match(r"== (\S+)", line)
    if m:
        cur = m.group(1); n += 1
        continue
    m = re.match(r"\s+(base|head): status=", line)
    if m:
        side = m.group(1)
        continue
    m = re.match(r"\s+(\S+): nolog=(.*) twin=(.*)$", line)
    if m and side == "head":
        nolog = set(ast.literal_eval(m.group(2)) or []) if m.group(2) != "None" else set()
        twin = set(ast.literal_eval(m.group(3)) or []) if m.group(3) != "None" else set()
        if nolog - twin:
            bad.append((cur, m.group(1), sorted(nolog - twin)))
print(f"{n} no-log/twin pairs; head no-log prompt paths beyond the twin: {len(bad)}")
for b in bad:
    print(" ", b)
