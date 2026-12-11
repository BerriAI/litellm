"""Estimates the floor for a first completion: which loaded modules run any code during a call, and what the rest cost to import.

Usage: needed.py <importtime-trace of `import litellm; litellm.completion(...)`> [model]
"""

import collections, re, sys, threading

import litellm

model = sys.argv[2] if len(sys.argv) > 2 else "anthropic/claude-3-haiku"
call = lambda: litellm.completion(model=model, messages=[{"role": "user", "content": "hi"}], mock_response="x")
call()
by_file = {getattr(m, "__file__", None): n for n, m in list(sys.modules.items())}
ran = set()


def prof(frame, event, arg):
    if event == "call":
        ran.add(frame.f_code.co_filename)


threading.setprofile(prof)
sys.setprofile(prof)
call()
sys.setprofile(None)
threading.setprofile(None)
used = {by_file[f] for f in ran if f in by_file}
instantiated = set()
import gc

for obj in gc.get_objects():
    try:
        instantiated.add(type(obj).__module__)
    except Exception:
        pass
self_ms = {}
for line in open(sys.argv[1]):
    m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", line)
    if m:
        self_ms[m[4]] = int(m[1]) / 1e3


def group(n):
    p = n.split(".")
    return ".".join(p[:3]) if p[:2] == ["litellm", "llms"] else ".".join(p[:2]) if p[0] == "litellm" else p[0]


tot = collections.Counter()
idle = collections.Counter()
for n, ms in self_ms.items():
    tot[group(n)] += ms
    if n not in used and n not in instantiated:
        idle[group(n)] += ms
print(f"{len(self_ms)} modules imported, {sum(self_ms.values()):.0f}ms self time (importtime inflates this ~15%)")
print(
    f"{sum(1 for n in self_ms if n not in used and n not in instantiated)} modules ran no code and built no live object in a call: {sum(idle.values()):.0f}ms"
)
for g, ms in idle.most_common(28):
    print(f"{ms:6.0f}ms idle of {tot[g]:5.0f}ms  {g}")
