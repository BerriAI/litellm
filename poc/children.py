"""children.py <trace> <module> [min_ms]: direct imports of <module> that were first loaded by it, with cumulative ms."""

import re, sys

rows = []
for line in open(sys.argv[1]):
    m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", line)
    if m:
        rows.append((int(m[1]), int(m[2]), len(m[3]) // 2, m[4]))
floor = float(sys.argv[3]) if len(sys.argv) > 3 else 8
i = max(i for i, r in enumerate(rows) if r[3] == sys.argv[2])
d0, j, out = rows[i][2], i - 1, []
while j >= 0 and rows[j][2] > d0:
    if rows[j][2] == d0 + 1 and rows[j][1] >= floor * 1000:
        out.append(rows[j])
    j -= 1
print(f"{sys.argv[2]}: {rows[i][1] / 1e3:.0f}ms cumulative, {rows[i][0] / 1e3:.0f}ms self")
for s, c, d, n in reversed(out):
    print(f"  {c / 1e3:5.0f}ms {n}")
