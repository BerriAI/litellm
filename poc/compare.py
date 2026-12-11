"""POC: `python poc/compare.py DIR [DIR ...] ` times cold-process scenarios in each checkout, interleaved."""

import os, statistics, subprocess, sys

PY = os.path.expanduser("~/repos/litellm/.venv/bin/python")
ENV = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYDANTIC_DISABLE_PLUGINS": "1"}
T = "import time,sys;t=time.perf_counter();"
E = ";print(time.perf_counter()-t, len(sys.modules), len([m for m in sys.modules if m.startswith('litellm.llms.')]))"
CALL = "litellm.completion(model='{m}',messages=[{{'role':'user','content':'hi'}}],mock_response='x')"
SCENARIOS = {
    "import litellm": T + "import litellm" + E,
    "import + anthropic completion": T + "import litellm;" + CALL.format(m="anthropic/claude-3-haiku") + E,
    "import + openai completion": T + "import litellm;" + CALL.format(m="gpt-4o-mini") + E,
    "import + bedrock completion": T
    + "import litellm;"
    + CALL.format(m="bedrock/anthropic.claude-3-haiku-20240307-v1:0")
    + E,
    "from litellm import Router": T + "from litellm import Router" + E,
}
N = int(os.environ.get("N", 9))
res = {}
for _ in range(N):
    for d in sys.argv[1:]:
        for name, code in SCENARIOS.items():
            out = subprocess.run([PY, "-c", code], env=ENV, cwd=d, capture_output=True, text=True)
            if out.returncode:
                res[(d, name)] = out.stderr.strip().splitlines()[-1]
                continue
            t, mods, prov = out.stdout.split()[-3:]
            res.setdefault((d, name), []).append((float(t), int(mods), int(prov)))
for name in SCENARIOS:
    for d in sys.argv[1:]:
        r = res[(d, name)]
        if isinstance(r, str):
            print(f"{name:32s} {os.path.basename(d):14s} FAILED {r}")
            continue
        ts = sorted(x[0] for x in r)
        print(
            f"{name:32s} {os.path.basename(d):14s} min {ts[0]:.2f}s median {statistics.median(ts):.2f}s  modules {r[0][1]}  provider modules {r[0][2]}"
        )
