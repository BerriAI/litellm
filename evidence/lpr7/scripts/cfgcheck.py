"""Start each tree's proxy with an invalid no_log_mode value, record whether it serves /health/liveliness, stop it by PID."""
import os, subprocess, sys, time
from pathlib import Path
import httpx
RIG = Path(__file__).resolve().parent
OUT = RIG.parent / "out" / "config-invalid"
PY = "~/wt/lit11195/.venv/bin/python3"
LITELLM = "~/wt/lit11195/.venv/bin/litellm"
for side, tree, port in (("base", "~/wt/lit11195-lpr-b3", 31515), ("head", "~/wt/lit11195-lpr-h4", 31516)):
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "PYTHONPATH": tree, "LITELLM_MASTER_KEY": "RIGKEY-cfg",
           "LITELLM_LOG": "ERROR", "DISABLE_SCHEMA_UPDATE": "true"}
    log = open(OUT / f"proxy-{side}.log", "w")
    p = subprocess.Popen([PY, LITELLM, "--config", str(RIG / "conf/config-invalid.yaml"), "--port", str(port)],
                         cwd=str(RIG), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    state = "no answer in 90s"
    for _ in range(90):
        if p.poll() is not None:
            state = f"exited rc={p.returncode}"; break
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health/liveliness", timeout=2).status_code == 200:
                state = "serving"; break
        except Exception:
            pass
        time.sleep(1)
    if p.poll() is None:
        os.killpg(p.pid, 9); p.wait()
    print(side, state)
    (OUT / f"result-{side}.txt").write_text(state + "\n")
