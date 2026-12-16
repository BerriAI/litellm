"""launch4.py <side base|fff0|head> <flag unset|true|false> <config> <workers> <log> <label> <ddtrace 0|1>

Starts the proxy from the worktree on :15900 in its own session, waits for liveliness, and proves which tree it runs
(with the same cwd and env as the proxy). The caller patches/restores the tree; this refuses a tree that disagrees
with <side>."""
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WT = "/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd"
RIG = "/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd/.cvm-out/lpr"
R4 = RIG + "/rb4b9"
DD = R4 + "/ddpkgs"
side, flag, config, workers, log, label, use_dd = sys.argv[1:8]

named = Path(WT, "litellm/integrations/otel/plumbing/named_trace.py").read_text()
mount = Path(WT, "litellm/integrations/otel/mount.py").read_text()
pre_call = Path(WT, "litellm/proxy/litellm_pre_call_utils.py").read_text()
relay = Path(WT, "litellm/proxy/pass_through_endpoints/pass_through_endpoints.py").read_text()
llm_relay = Path(WT, "litellm/proxy/pass_through_endpoints/llm_passthrough_endpoints.py").read_text()
plugin = Path(WT, "litellm/proxy/plugin_routes.py").read_text()
admin = Path(WT, "litellm/proxy/admin_mcp.py").read_text()
a807_marks = ("def ignores_context_propagation" in named, "class _WithoutCallerBaggage" in mount,
              "def _ignores_context_propagation" in pre_call, "def without_ignored_caller_trace_context" in relay,
              "without_ignored_caller_trace_context(safe_get_request_headers(request))" in llm_relay)
fff0_marks = ("preserving_trace_context" in relay, "without_ignored_caller_trace_context" in plugin,
              "def _keep_sdk_spans_off_ignored_trace_context" in admin)
new_marks = ("def the_proxy_trace_context" in relay, "the_proxy_trace_context()" in plugin)
tree = ("head" if all(a807_marks) and all(fff0_marks) and all(new_marks) else
        "fff0" if all(a807_marks) and all(fff0_marks) and not any(new_marks) else
        "base" if not any(a807_marks) and not any(fff0_marks) and not any(new_marks) else "mixed")
if tree != side:
    sys.exit(f"tree does not match side={side}: tree looks like {tree} a807_marks={a807_marks} fff0_marks={fff0_marks} new_marks={new_marks}")

wanted = {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_LICENSE", "AWS_REGION_NAME"}
env = {k: v for k, v in os.environ.items()
       if not k.startswith(("AWS_", "OTEL_", "LITELLM_", "ANTHROPIC", "OPENAI", "DD_", "PYTHONPATH"))}
for k in wanted:
    if os.environ.get(k):
        env[k] = os.environ[k]
env.update(
    PYTHONPATH=WT,
    DATABASE_URL="postgresql://llmproxy:${LPR_PG_PASSWORD}@127.0.0.1:15901/litellm",
    LITELLM_MASTER_KEY=Path(RIG, "master.key").read_text().strip(),
    LITELLM_OTEL_V2="true",
    OTEL_SERVICE_NAME=f"lpr4-{label}",
    ANTHROPIC_API_BASE="http://127.0.0.1:15910",
    CURSOR_API_BASE="http://127.0.0.1:15912",
    CURSOR_API_KEY="<redacted>",
    PATH=f"{WT}/.venv/bin:" + env.get("PATH", "/usr/bin:/bin"),
    DISABLE_SCHEMA_UPDATE="true",
    LPR_BAG_OUT=f"{R4}/bag-{label}.jsonl",
    LPR_CTX_ERR_OUT=f"{R4}/ctxerr-{label}.log",
    LITELLM_ENABLE_ADMIN_MCP="true",
)
if os.environ.get("LPR_V1") == "1":
    # OTel v1: no LITELLM_OTEL_V2; the v1 "otel" callback exports to the same Jaeger over OTLP/HTTP
    env.pop("LITELLM_OTEL_V2")
    env.update(OTEL_EXPORTER="otlp_http", OTEL_ENDPOINT="http://127.0.0.1:15902/v1/traces")
if flag != "unset":
    env["OTEL_IGNORE_CONTEXT_PROPAGATION"] = flag
if use_dd == "1":
    env.update(
        PYTHONPATH=f"{DD}/ddtrace/bootstrap:{WT}:{DD}",
        DD_TRACE_AGENT_URL="http://127.0.0.1:15950",
        DD_SERVICE=f"lpr4-{label}",
        DD_REMOTE_CONFIGURATION_ENABLED="false",
        DD_INSTRUMENTATION_TELEMETRY_ENABLED="false",
        DD_TRACE_STARTUP_LOGS="false",
    )
    if os.environ.get("LPR_DD_OTEL") == "1":
        env["DD_TRACE_OTEL_ENABLED"] = "true"
for p in (env["LPR_BAG_OUT"], env["LPR_CTX_ERR_OUT"]):
    Path(p).write_text("")

probe = subprocess.run(
    [f"{WT}/.venv/bin/python", "-c",
     "import litellm,sys; print(litellm.__file__); print('ddtrace' if 'ddtrace' in sys.modules else 'no-ddtrace')"],
    cwd=R4, env=env, capture_output=True, text=True, check=True,
).stdout.split()
if not probe[0].startswith(WT + "/"):
    sys.exit(f"litellm loaded from {probe[0]}, not {WT}")

with open(log, "wb") as out:
    proc = subprocess.Popen(
        [f"{WT}/.venv/bin/litellm", "--config", config, "--port", "15900", "--num_workers", workers],
        cwd=R4, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
    )
Path(R4, "proxy.pid").write_text(str(proc.pid))
deadline = time.time() + 300
while time.time() < deadline:
    if proc.poll() is not None:
        sys.exit(f"proxy exited {proc.returncode}; see {log}")
    try:
        with urllib.request.urlopen("http://127.0.0.1:15900/health/liveliness", timeout=3) as r:
            if r.status == 200:
                break
    except Exception:
        pass
    time.sleep(2)
else:
    sys.exit("proxy never became live")
time.sleep(8)
text = Path(log).read_text(errors="replace")
print(f"dd_otel={env.get('DD_TRACE_OTEL_ENABLED')} side={side} flag={flag} label={label} pid={proc.pid} litellm={probe[0]} probe_ddtrace={probe[1]} "
      f"workers_started={text.count('Started server process')} startup_complete={text.count('Application startup complete')}")
if "Address already in use" in text:
    sys.exit("bind error in log")
