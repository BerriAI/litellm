"""Usage: subtree.py <importtime-trace> <module> [min_ms]  Prints the heavy imports under <module>, with who imports them."""

import re, sys

rows = []
for line in open(sys.argv[1]):
    m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", line)
    if m:
        rows.append((int(m[1]), int(m[2]), len(m[3]) // 2, m[4]))
parent, stack = {}, []
for i in range(len(rows) - 1, -1, -1):
    while stack and rows[stack[-1]][2] >= rows[i][2]:
        stack.pop()
    parent[i] = stack[-1] if stack else None
    stack.append(i)
root = max(i for i, r in enumerate(rows) if r[3] == sys.argv[2])
floor = float(sys.argv[3]) if len(sys.argv) > 3 else 25
print(f"{rows[root][1] / 1e3:.0f}ms total under {sys.argv[2]}")
for i in range(root - 1, -1, -1):
    if rows[i][2] <= rows[root][2]:
        break
    if rows[i][1] / 1e3 >= floor:
        print(
            f"{'  ' * (rows[i][2] - rows[root][2])}{rows[i][1] / 1e3:.0f}ms (self {rows[i][0] / 1e3:.0f}) {rows[i][3]}"
        )
