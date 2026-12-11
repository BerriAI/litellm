"""POC import benchmark: `python poc/bench.py [N]` prints best-of-N wall time and the top eager import roots."""

import collections, os, re, subprocess, sys

ENV = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYDANTIC_DISABLE_PLUGINS": "1"}
PY = sys.executable
N = int(sys.argv[1]) if len(sys.argv) > 1 else 7
SNIPPET = "import time;t=time.perf_counter();import litellm;print(time.perf_counter()-t)"


def cat(n):
    p = n.split(".")
    if n.startswith("litellm.llms.") and p[2] not in ("base_llm", "custom_httpx", "custom_llm"):
        return "provider"
    if n.startswith("litellm.integrations"):
        return "integrations"
    if p[0] == "openai":
        return "openai_sdk"
    return None


times = sorted(
    float(subprocess.run([PY, "-c", SNIPPET], env=ENV, capture_output=True, text=True).stdout.split()[-1])
    for _ in range(N)
)
print(f"import litellm: best {times[0]:.2f}s median {times[len(times) // 2]:.2f}s")
out = subprocess.run(
    [PY, "-X", "importtime", "-c", "import litellm,sys;sys.stderr.write('NMODS %d\\n'%len(sys.modules))"],
    env=ENV,
    capture_output=True,
    text=True,
).stderr
rows = [
    (int(m[1]), int(m[2]), len(m[3]), m[4]) for m in re.finditer(r"import time:\s+(\d+) \|\s+(\d+) \|( +)(\S+)", out)
]
parent, stack = {}, []
for s, c, d, n in rows:
    while stack and stack[-1][0] > d:
        parent[stack.pop()[1]] = n
    stack.append((d, n))
agg, cnt, roots = collections.Counter(), collections.Counter(), collections.Counter()
for s, c, d, n in rows:
    chain = [n]
    while chain[-1] in parent:
        chain.append(parent[chain[-1]])
    root = next((a for a in reversed(chain) if cat(a)), None)
    k = cat(root) if root else "core"
    agg[k] += s
    cnt[k] += 1
    if root:
        roots[(root, parent.get(root, "?"))] += s
print(re.search(r"NMODS \d+", out)[0], "traced total %.0fms" % (sum(agg.values()) / 1e3))
for k, v in agg.most_common():
    print(f"  {v / 1e3:7.0f}ms {cnt[k]:5d} mods {k}")
print("top eager roots (root <- importer):")
for (r, p), v in roots.most_common(int(os.environ.get("TOP", 25))):
    print(f"  {v / 1e3:6.1f}ms {r} <- {p}")
core = collections.Counter()
for s, c, d, n in rows:
    chain = [n]
    while chain[-1] in parent:
        chain.append(parent[chain[-1]])
    if not any(cat(a) for a in chain):
        p = n.split(".")
        core[".".join(p[:2]) if p[0] == "litellm" else p[0]] += s
print("core breakdown:", [(k, round(v / 1e3)) for k, v in core.most_common(14)])
