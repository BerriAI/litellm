"""Usage: why.py <trace> <module-prefix>...  Prints the import chain that first loads each prefix, and its cumulative ms."""
import re, sys

rows = []
for line in open(sys.argv[1]):
    m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", line)
    if m:
        rows.append((int(m[2]), len(m[3]) // 2, m[4]))
parent, stack = {}, []
for i in range(len(rows) - 1, -1, -1):
    while stack and rows[stack[-1]][1] >= rows[i][1]:
        stack.pop()
    parent[i] = stack[-1] if stack else None
    stack.append(i)
for prefix in sys.argv[2:]:
    hits = [i for i, r in enumerate(rows) if r[2] == prefix or r[2].startswith(prefix + ".")]
    if not hits:
        print(prefix, "not loaded")
        continue
    top = max(hits, key=lambda i: rows[i][0])
    chain, i = [], top
    while i is not None:
        chain.append(rows[i][2])
        i = parent[i]
    print(f"{rows[top][0] / 1e3:.0f}ms {' <- '.join(chain[:7])}")
