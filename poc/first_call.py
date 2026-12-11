"""first_call.py [N] [model] [setup-statement]: min/median of cold `import litellm` and first mocked completion, in ms."""

import os, statistics, subprocess, sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 7
MODEL = sys.argv[2] if len(sys.argv) > 2 else "anthropic/claude-3-haiku"
SETUP = sys.argv[3] if len(sys.argv) > 3 else "pass"
ENV = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYDANTIC_DISABLE_PLUGINS": "1"}
CODE = f"""
import time,sys,gc
t=time.perf_counter()
import litellm
a=time.perf_counter()
{SETUP}
r=litellm.completion(model={MODEL!r},messages=[{{'role':'user','content':'hi'}}],mock_response='x')
assert r.choices[0].message.content=='x'
print(a-t, time.perf_counter()-a, len(sys.modules), len([m for m in sys.modules if m.startswith('litellm.llms.')]))
"""
runs = [
    subprocess.run([sys.executable, "-c", CODE], env=ENV, capture_output=True, text=True, check=True).stdout.split()
    for _ in range(N)
]
imp, call = [float(r[0]) * 1e3 for r in runs], [float(r[1]) * 1e3 for r in runs]
total = [a + b for a, b in zip(imp, call)]
print(
    f"{MODEL}: import min {min(imp):.0f} | first call min {min(call):.0f} med {statistics.median(call):.0f} | total min {min(total):.0f} | modules {runs[0][2]} provider modules {runs[0][3]}"
)
