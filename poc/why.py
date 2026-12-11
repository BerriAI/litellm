"""why.py <importtime trace> <module>: prints the import chain that first loaded <module>."""

import re, sys

rows = []
for line in open(sys.argv[1]):
    m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", line)
    if m:
        rows.append((int(m[1]), int(m[2]), len(m[3]) // 2, m[4]))
for target in sys.argv[2:]:
    i = next(i for i, r in enumerate(rows) if r[3] == target)
    depth = rows[i][2]
    chain = [rows[i]]
    for r in rows[i + 1 :]:
        if r[2] < depth:
            chain.append(r)
            depth = r[2]
    print(" <- ".join(f"{n}({c // 1000})" for s, c, d, n in chain))
