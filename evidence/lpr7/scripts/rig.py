"""PR 58679 /live-pr-risk round 7 rig (Mac run): head d208bd063d2 vs base 54648499a11 (prev: round 6 head 6981703eec7), same config, same scenarios, same order.

usage: rig.py <cell> [--workers N] [--reps R] [--scen s01,s02,...] [--side base|head] [--concurrency C]

Each side gets its own Postgres container, forwarding recorder in front of api.openai.com, generic_api sink,
admin callback log, guardrail log, and proxy port. Jaeger is shared, split by OTEL_SERVICE_NAME. Raw outputs
land in lpr7/out/<cell>-<W>w/. Copied from the round 6 rig; round 7 adds key-level disabled callback lists that mix
strings with numbers, booleans, null, nested lists and objects (m01 to m30, g15 to g17).
"""

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

NS = "lpr7x58679"
RIG = Path("~/rigs/lit11195/stamp/lpr7/rig")
OUT = RIG.parent / "out"
CONF = RIG / "conf"
VENV = Path("~/wt/lit11195/.venv")
TREES = {"base": Path("~/wt/lit11195-lpr-b3"), "head": Path("~/wt/lit11195-lpr-h7"),
         "prev": Path("~/wt/lit11195-lpr-h6")}  # prev: the round 6 head 6981703eec7, for the commit delta
SHAS = {"base": "54648499a115df1eb7c1a8bcd01fa24456fcf2c6", "head": "d208bd063d2fafba4a00191b09bdf9201ba054a4",
        "prev": "6981703eec7a439c04ad099f4f649895562d63af"}
PORTS = {
    "base": {"proxy": 29700, "rec": 29702, "sink": 29704, "pg": 29708, "gg": 29718, "arec": 29722, "grec": 29724, "akrec": 29728},
    "head": {"proxy": 29701, "rec": 29703, "sink": 29705, "pg": 29709, "gg": 29719, "arec": 29723, "grec": 29725, "akrec": 29729},
    "prev": {"proxy": 29714, "rec": 29715, "sink": 29716, "pg": 29717, "gg": 29720, "arec": 29726, "grec": 29727, "akrec": 29730},
}
JAEGER_OTLP, JAEGER_QUERY = 29706, 29707
BLACKHOLE_PORT = 29710
MINIO_PORT = 29711
COLLECTOR_PORTS = {"base": 29712, "head": 29713}
PG_CONTAINERS = {"base": f"{NS}-pg-a", "head": f"{NS}-pg-b", "prev": f"{NS}-pg-c"}
JAEGER = f"{NS}-jaeger"
DOCKER = "~/.local/bin/docker"
LSOF = "/usr/sbin/lsof"
REC = RIG / "recorder.py"  # skill recorder plus connect-level retry (never reaches the destination twice)
ENV_KEYS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_LICENSE")

REDACT = "  no_log_mode: redact\n"
S3_PARAMS = (
    "  s3_callback_params:\n    s3_bucket_name: os.environ/S3_BUCKET\n    s3_region_name: us-east-1\n"
    f"    s3_endpoint_url: http://127.0.0.1:{MINIO_PORT}\n    s3_aws_access_key_id: os.environ/S3_KEY\n"
    "    s3_aws_secret_access_key: os.environ/S3_SECRET\n"
)
BASE_CALLBACKS = '["prometheus", "generic_api", "otel", "lpr_cb.handler"]'
WHOLE_CB = '["prometheus", "generic_api", "otel", "lpr_cb.handler", "langfuse", "datadog"]'
GG_MODELS = """  - model_name: gpt-silent-gg
    litellm_params: {model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/WIRE_BASE, silent_model: gpt-shadow-gg, guardrails: ["gg-post"]}
  - model_name: gpt-shadow-gg
    litellm_params: {model: openai/gpt-4o-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/WIRE_BASE, guardrails: ["gg-post"]}
"""
GG_GUARD = """  - guardrail_name: gg-post
    litellm_params:
      guardrail: generic_guardrail_api
      mode: post_call
      api_base: os.environ/GG_BASE
      extra_headers: ["x-tenant-id"]
      unreachable_fallback: fail_open
"""
AKTO_MODELS = """  - model_name: gpt-silent-ak
    litellm_params: {model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/WIRE_BASE, silent_model: gpt-shadow-ak, guardrails: ["akto-post"]}
  - model_name: gpt-shadow-ak
    litellm_params: {model: openai/gpt-4o-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/WIRE_BASE, guardrails: ["akto-post"]}
"""
AKTO_GUARD = """  - guardrail_name: akto-post
    litellm_params:
      guardrail: akto
      mode: post_call
      akto_base_url: os.environ/AKTO_REC_BASE
      akto_api_key: os.environ/AKTO_API_KEY
      akto_vxlan_id: "policy:AGENTIC"
      unreachable_fallback: fail_open
"""
ADAPT_MODELS = """  - model_name: ad-a
    litellm_params: {model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/WIRE_BASE}
  - model_name: ad-b
    litellm_params: {model: openai/gpt-4o-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/WIRE_BASE}
  - model_name: adaptive
    litellm_params:
      model: auto_router/adaptive_router
      adaptive_router_default_model: ad-a
      adaptive_router_config:
        available_models: ["ad-a", "ad-b"]
"""

CELL_SETTINGS = {
    "unset": {"litellm": ""},
    "redact": {"litellm": REDACT},
    "redactv2": {"litellm": REDACT, "otel_v2": True},
    "unsetv2": {"litellm": "", "otel_v2": True},
    "skip": {"litellm": "  no_log_mode: skip\n"},
    "gdisable": {"litellm": REDACT + "  global_disable_no_log_param: true\n"},
    "fail": {"litellm": REDACT},
    "promlab": {"litellm": REDACT + '  custom_prometheus_metadata_labels: ["metadata.lpr_label"]\n'},
    "promlabunset": {"litellm": '  custom_prometheus_metadata_labels: ["metadata.lpr_label"]\n'},
    "s3leg": {"litellm": REDACT + '  success_callback: ["s3"]\n' + S3_PARAMS},
    "s3v2": {"litellm": REDACT + S3_PARAMS, "callbacks": '["prometheus", "generic_api", "otel", "lpr_cb.handler", "s3_v2"]'},
    "s3v2silent": {"litellm": REDACT + S3_PARAMS, "callbacks": '["prometheus", "generic_api", "otel", "lpr_cb.handler", "s3_v2"]'},
    # collector cells: the gateway pushes spend events to a per-side sidecar; *fb cells run no sidecar, so every
    # event takes the in-process fallback built from the same serialized event
    "collector": {"litellm": REDACT, "collector": True},
    "collectorfb": {"litellm": REDACT, "collector": False},
    "collectorunset": {"litellm": "", "collector": True},
    # same as collector / collectorfb at INFO level, to show the producer connecting or falling back in the logs
    "collectorlog": {"litellm": REDACT, "collector": True, "env": {"LITELLM_LOG": "INFO"}},
    "collectorfblog": {"litellm": REDACT, "collector": False, "env": {"LITELLM_LOG": "INFO"}},
    # Rust spend log builder (spend logs ledger) instead of the legacy builder
    "budget": {"litellm": REDACT},
    "speech": {"litellm": REDACT},
    "silent": {"litellm": REDACT},
    "silentunset": {"litellm": ""},
    "silentskip": {"litellm": "  no_log_mode: skip\n"},
    "silentgd": {"litellm": REDACT + "  global_disable_no_log_param: true\n"},
    "silentv2": {"litellm": REDACT, "otel_v2": True},
    "silentv2unset": {"litellm": "", "otel_v2": True},
    # whole-payload loggers: Langfuse (OTLP export) and Datadog (agent mode), both pointed at the per-side sink
    "whole": {"litellm": REDACT, "callbacks": '["prometheus", "generic_api", "otel", "lpr_cb.handler", "langfuse", "datadog"]'},
    "budgetunset": {"litellm": ""},
    "ledger": {"litellm": REDACT, "general": "  use_spend_logs_ledger: true\n"},
    # a real OpenAI vector store searched by the pre-call hook (nested avector_store_search call)
    "vs": {"litellm": REDACT, "top": """vector_store_registry:
  - vector_store_name: lpr4-lighthouse
    litellm_params:
      vector_store_id: vs_6b2a33e64b148191a80ddf18ee316674
      custom_llm_provider: openai
      api_key: os.environ/OPENAI_API_KEY
      api_base: os.environ/WIRE_BASE
      vector_store_description: lighthouse handbook
"""},
    # the built-in content filter guardrail blocks a keyword and masks another (no vendor)
    # round 5 cells: shadow callback-disable header (Langfuse via OTLP to the sink), and hidden_params capture
    "shdr": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True},
    # generic guardrail API (post_call, extra_headers x-tenant-id) on the silent primary and on its shadow deployment
    "gg": {"litellm": REDACT, "models": GG_MODELS, "guardrails": GG_GUARD, "gg": True},
    "ggunset": {"litellm": "", "models": GG_MODELS, "guardrails": GG_GUARD, "gg": True},
    "shdrrep": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True},
    # round 6: no license (dynamic callback disabling is a premium feature), and admin-disabled dynamic disabling
    "nolic": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True, "nolicense": True},
    "adcd": {"litellm": REDACT + "  allow_dynamic_callback_disabling: false\n", "callbacks": WHOLE_CB, "langfuse": True},
    "shdr6": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True},
    "shdr7": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True},
    "gg7": {"litellm": REDACT, "models": GG_MODELS, "guardrails": GG_GUARD, "gg": True, "callbacks": WHOLE_CB, "langfuse": True},
    "shdrvt": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True, "otel_v2": True},
    # same as shdr7 and gg7, for the concurrent 4-worker leg (requests spread over every worker)
    "shdr7c": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True},
    "gg7c": {"litellm": REDACT, "models": GG_MODELS, "guardrails": GG_GUARD, "gg": True, "callbacks": WHOLE_CB, "langfuse": True},
    "nolict": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True, "nolicense": True},
    "adcdt": {"litellm": REDACT + "  allow_dynamic_callback_disabling: false\n", "callbacks": WHOLE_CB, "langfuse": True},
    "akto6": {"litellm": REDACT, "models": AKTO_MODELS, "guardrails": AKTO_GUARD, "akto": True},
    "akto6unset": {"litellm": "", "models": AKTO_MODELS, "guardrails": AKTO_GUARD, "akto": True},
    "gg6": {"litellm": REDACT, "models": GG_MODELS, "guardrails": GG_GUARD, "gg": True, "callbacks": WHOLE_CB, "langfuse": True},
    "shdrunset": {"litellm": "", "callbacks": WHOLE_CB, "langfuse": True},
    "shdrgd": {"litellm": REDACT + "  global_disable_no_log_param: true\n", "callbacks": WHOLE_CB, "langfuse": True},
    "shdrv2": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True, "otel_v2": True},
    "hp": {"litellm": REDACT, "callbacks": WHOLE_CB, "langfuse": True},
    # adaptive router cells (e1b491a9e87 AdaptiveRouterPostCallHook skip); DEBUG logs carry the bandit updates
    "adapt": {"litellm": REDACT, "models": ADAPT_MODELS, "env": {"LITELLM_LOG": "DEBUG"}},
    "adaptunset": {"litellm": "", "models": ADAPT_MODELS, "env": {"LITELLM_LOG": "DEBUG"}},
    "adaptgd": {"litellm": REDACT + "  global_disable_no_log_param: true\n", "models": ADAPT_MODELS, "env": {"LITELLM_LOG": "DEBUG"}},
    "cfilter": {"litellm": REDACT, "guardrails": """  - guardrail_name: lpr-cfilter
    litellm_params:
      guardrail: litellm_content_filter
      mode: pre_call
      default_on: true
      blocked_words:
        - {keyword: zebracrossing, action: BLOCK}
        - {keyword: tangerine, action: MASK}
"""},
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dotenv(keys):
    out = {}
    for line in Path("~/litellm/.env").read_text().splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k in keys:
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            out[k] = v
    missing = [k for k in keys if not out.get(k)]
    if missing:
        sys.exit(f"missing credentials: {missing}")
    return out


def port_pids(port):
    r = subprocess.run([LSOF, "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True)
    return [int(p) for p in r.stdout.split()]


def _is_mine(pid):
    """A listener is this rig's only if its process-group leader runs from the lpr4 rig dir or its config."""
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return True
    cmd = subprocess.run(["/bin/ps", "-o", "command=", "-p", str(pgid)], capture_output=True, text=True).stdout
    return str(RIG) in cmd


def _group_members(pgid):
    """PIDs whose process group is `pgid` (a session this rig started with start_new_session=True)."""
    rows = subprocess.run(["/bin/ps", "-A", "-o", "pid=,pgid="], capture_output=True, text=True).stdout.split("\n")
    return [int(a) for a, b in (r.split() for r in rows if r.strip()) if int(b) == pgid]


def kill_pids(pgid):
    """Stop every process of a session this rig started, one plain `kill <pid>` (SIGTERM) per PID, then SIGKILL per
    PID for any that outlive 15 s. Never signals a process group id."""
    pids = _group_members(pgid)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(30):
        if not _group_members(pgid):
            return
        time.sleep(0.5)
    for pid in _group_members(pgid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def move_aside(path):
    """Never delete a directory: move an existing one aside under a timestamped name."""
    if path.exists():
        path.rename(path.with_name(path.name + ".old-" + time.strftime("%H%M%S")))


def free_port(port):
    """Free a port this rig owns. Never kills a listener another session started (e.g. the colima ssh mux)."""
    for pid in port_pids(port):
        if not _is_mine(pid):
            sys.exit(f"port {port} is held by pid {pid}, which is not this rig's; pick other ports")
        try:
            kill_pids(os.getpgid(pid))
        except ProcessLookupError:
            pass
    for _ in range(60):
        if not port_pids(port):
            return
        time.sleep(0.5)
    sys.exit(f"port {port} still busy")


def _reforward_docker_socket():
    """Re-forward the colima docker socket (never restarts colima)."""
    sock = Path.home() / ".colima/default/docker.sock"
    sock.unlink(missing_ok=True)
    subprocess.run(["ssh", "-F", str(Path.home() / ".colima/_lima/colima/ssh.config"), "-O", "forward",
                    "-L", f"{sock}:/var/run/docker.sock", "lima-colima"], capture_output=True, text=True)


def docker(*args, check=True):
    for attempt in range(4):
        r = subprocess.run([DOCKER, *args], capture_output=True, text=True)
        if "Cannot connect to the Docker daemon" not in r.stderr:
            break
        log("docker socket gone, re-forwarding (attempt", attempt + 1, ")")
        _reforward_docker_socket()
        time.sleep(2)
    if check and r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, [DOCKER, *args], r.stdout, r.stderr)
    return r


def ensure_infra():
    names = docker("ps", "-a", "--format", "{{.Names}}").stdout.split()
    for side, name in PG_CONTAINERS.items():
        if name not in names:
            docker("run", "-d", "--name", name, "-e", "POSTGRES_USER=llmproxy", "-e", "POSTGRES_PASSWORD=dbpassword9090",
                   "-e", "POSTGRES_DB=postgres", "-p", f"127.0.0.1:{PORTS[side]['pg']}:5432",
                   "public.ecr.aws/docker/library/postgres:16-alpine")
    if JAEGER not in names:
        docker("run", "-d", "--name", JAEGER, "-e", "COLLECTOR_OTLP_ENABLED=true",
               "-p", f"127.0.0.1:{JAEGER_QUERY}:16686", "-p", f"127.0.0.1:{JAEGER_OTLP}:4318",
               "quay.io/jaegertracing/all-in-one:1.62.0")
    for name in PG_CONTAINERS.values():
        docker("start", name, check=False)
        for _ in range(60):
            if docker("exec", name, "pg_isready", "-U", "llmproxy", check=False).returncode == 0:
                break
            time.sleep(1)
    docker("start", JAEGER, check=False)
    import socket
    for port in (*(PORTS[s]["pg"] for s in PG_CONTAINERS), JAEGER_OTLP, JAEGER_QUERY):
        for _ in range(20):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=3).close()
                break
            except OSError:
                time.sleep(1)
        else:
            sys.exit(f"host port {port} not forwarded; recreate the {NS} containers")


def fresh_db(side, db):
    name = PG_CONTAINERS[side]
    for _ in range(30):  # a fresh container answers pg_isready during initdb, then restarts
        if docker("exec", name, "psql", "-U", "llmproxy", "-d", "postgres", "-c", "select 1", check=False).returncode == 0:
            break
        time.sleep(2)
    docker("exec", name, "psql", "-U", "llmproxy", "-d", "postgres", "-c", f"DROP DATABASE IF EXISTS {db} WITH (FORCE)")
    docker("exec", name, "psql", "-U", "llmproxy", "-d", "postgres", "-c", f"CREATE DATABASE {db}")


def write_config(cell, extra_litellm=""):
    s = CELL_SETTINGS[cell]
    wire = "api_base: os.environ/WIRE_BASE"
    cfg = f"""model_list:
  - model_name: gpt-mini
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}}}
  - model_name: gpt-bad
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}, temperature: 99}}
  - model_name: embed-small
    litellm_params: {{model: openai/text-embedding-3-small, api_key: os.environ/OPENAI_API_KEY, {wire}}}
  - model_name: tts-small
    litellm_params: {{model: openai/tts-1, api_key: os.environ/OPENAI_API_KEY, {wire}}}
  - model_name: gpt-budget
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}, max_budget: 0.0000001, budget_duration: 1d}}
  - model_name: fb-primary
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: <redacted>
  - model_name: slow-up
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/BLACKHOLE_BASE, timeout: 8, max_retries: 0}}
  - model_name: slow-embed
    litellm_params: {{model: openai/text-embedding-3-small, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/BLACKHOLE_BASE, timeout: 8, max_retries: 0}}
  - model_name: gem-slow
    litellm_params: {{model: gemini/gemini-2.5-flash-lite, api_key: os.environ/GEMINI_API_KEY, api_base: os.environ/BLACKHOLE_ROOT, timeout: 8, max_retries: 0}}
  - model_name: claude-haiku
    litellm_params: {{model: anthropic/claude-haiku-4-5, api_key: os.environ/ANTHROPIC_API_KEY}}
  - model_name: gpt-silent
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}, silent_model: gpt-shadow}}
  - model_name: gpt-shadow
    litellm_params: {{model: openai/gpt-4o-mini, api_key: os.environ/OPENAI_API_KEY, {wire}}}
  - model_name: gpt-silent-bad
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}, silent_model: gpt-bad}}
  - model_name: gpt-silent-slow
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}, silent_model: slow-up}}
  - model_name: gpt-silent2
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}, silent_model: [gpt-shadow, claude-shadow]}}
  - model_name: claude-shadow
    litellm_params: {{model: anthropic/claude-haiku-4-5, api_key: os.environ/ANTHROPIC_API_KEY, api_base: os.environ/ANT_WIRE_BASE}}
  - model_name: claude-silent-c
    litellm_params: {{model: anthropic/claude-haiku-4-5, api_key: os.environ/ANTHROPIC_API_KEY, api_base: os.environ/ANT_WIRE_BASE, silent_model: claude-shadow}}
  - model_name: gpt-silent-gem
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}, silent_model: gem-shadow}}
  - model_name: gem-shadow
    litellm_params: {{model: gemini/gemini-2.5-flash-lite, api_key: os.environ/GEMINI_API_KEY, api_base: os.environ/GEM_WIRE_BASE}}
  - model_name: claude-silent
    litellm_params: {{model: anthropic/claude-haiku-4-5, api_key: os.environ/ANTHROPIC_API_KEY, silent_model: gpt-shadow}}
  - model_name: smart-router
    litellm_params:
      model: auto_router/complexity_router
      complexity_router_default_model: gpt-mini
      complexity_router_config: {{tiers: {{SIMPLE: gpt-mini, MEDIUM: gpt-mini, COMPLEX: gpt-mini, REASONING: gpt-mini}}}}
  - model_name: gem-flash
    litellm_params: {{model: gemini/gemini-2.5-flash-lite, api_key: os.environ/GEMINI_API_KEY}}
  - model_name: gpt-native-resp
    litellm_params: {{model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, {wire}}}
{s.get('models', '')}router_settings:
  fallbacks: [{{"fb-primary": ["gpt-mini"]}}]
{s.get('router', '')}litellm_settings:
  callbacks: {s.get('callbacks', BASE_CALLBACKS)}
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
{s['litellm']}{extra_litellm}guardrails:
  - guardrail_name: lpr-guard
    litellm_params: {{guardrail: lpr_guard.LprGuard, mode: pre_call, default_on: true}}
{s.get('guardrails', '')}general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 1
{s.get('general', '')}{s.get('top', '')}"""
    path = CONF / f"config-{cell}.yaml"
    path.write_text(cfg)
    return path


def start_bg(cmd, env, cwd, out):
    f = open(out, "w")
    return subprocess.Popen(cmd, env=env, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)


def wait_listen(port, proc, tries=600):
    for _ in range(tries):
        if proc.poll() is not None:
            return False
        if port_pids(port):
            return True
        time.sleep(0.25)
    return False


class Side:
    def __init__(self, side, cell, out, creds, master, workers):
        self.side, self.cell, self.out, self.workers = side, cell, out, workers
        self.p = PORTS[side]
        self.tree = TREES[side]
        self.master = master
        self.creds = creds
        self.procs = []
        self.base_url = f"http://127.0.0.1:{self.p['proxy']}"
        self.db = f"c_{cell}_{workers}w"
        self.cwd = RIG / side
        self.cwd.mkdir(exist_ok=True)
        self.service = f"{NS}-{cell}-{workers}w-{side}"

    def env(self):
        t = str(self.tree)
        e = {
            "PATH": f"{VENV}/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
            "HOME": os.environ["HOME"],
            "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
            "PYTHONPATH": f"{t}:{t}/litellm/enterprise:{t}/litellm/proxy-extras:{RIG}/prisma_gen",
            "LITELLM_UI_PATH": str(RIG / f"ui-{self.side}"),
            "DATABASE_URL": f"postgresql://llmproxy:dbpassword9090@127.0.0.1:{self.p['pg']}/{self.db}",
            "LITELLM_MASTER_KEY": self.master,
            "WIRE_BASE": f"http://127.0.0.1:{self.p['rec']}/v1",
            "BLACKHOLE_BASE": f"http://127.0.0.1:{BLACKHOLE_PORT}/v1",
            "BLACKHOLE_ROOT": f"http://127.0.0.1:{BLACKHOLE_PORT}",
            "GENERIC_LOGGER_ENDPOINT": f"http://127.0.0.1:{self.p['sink']}/log",
            "GG_BASE": f"http://127.0.0.1:{self.p['gg']}",
            "ANT_WIRE_BASE": f"http://127.0.0.1:{self.p['arec']}",
            "GEM_WIRE_BASE": f"http://127.0.0.1:{self.p['grec']}/v1beta",
            "OTEL_EXPORTER": "otlp_http",
            "OTEL_ENDPOINT": f"http://127.0.0.1:{JAEGER_OTLP}",
            "OTEL_SERVICE_NAME": self.service,
            "LPR_CB_OUT": str(self.out / f"cb-{self.side}.jsonl"),
            "LPR_GUARD_OUT": str(self.out / f"guard-{self.side}.jsonl"),
            "TIMEOUT_WORKER_HEALTHCHECK": "60",
            "LITELLM_LOG": "ERROR",
            **self.creds,
        }
        s = CELL_SETTINGS[self.cell]
        if self.cell.startswith("s3"):
            e.update({"S3_BUCKET": f"{NS}-{self.cell}-{self.side}", "S3_KEY": f"{NS}minio",
                      "S3_SECRET": (RIG / ".minio").read_text().strip()})
        if s.get("otel_v2"):
            e["LITELLM_OTEL_V2"] = "true"
        if s.get("akto"):
            from urllib.parse import urlsplit
            e["AKTO_API_KEY"] = dotenv(("AKTO_API_KEY",))["AKTO_API_KEY"]
            e["AKTO_REC_BASE"] = f"http://127.0.0.1:{self.p['akrec']}" + urlsplit(dotenv(("AKTO_GUARDRAIL_API_BASE",))["AKTO_GUARDRAIL_API_BASE"]).path.rstrip("/")
        if s.get("nolicense"):
            e.pop("LITELLM_LICENSE", None)
        e.update(s.get("env", {}))
        if self.cell == "whole" or s.get("langfuse"):
            e.update({"LANGFUSE_HOST": f"http://127.0.0.1:{self.p['sink']}", "LANGFUSE_PUBLIC_KEY": "pk-lf-lpr7x58679",
                      "LANGFUSE_SECRET_KEY": "sk-lf-lpr7x58679", "LANGFUSE_FLUSH_INTERVAL": "1",
                      "LITELLM_DD_AGENT_HOST": "127.0.0.1", "LITELLM_DD_AGENT_PORT": str(self.p["sink"]), "DD_BATCH_SIZE": "1"})
        if "collector" in s:
            e.update({"LITELLM_COLLECTOR_ENABLED": "true", "LITELLM_COLLECTOR_ON_UNAVAILABLE": "fallback",
                      "LITELLM_COLLECTOR_ADDRESS": f"tcp://127.0.0.1:{COLLECTOR_PORTS[self.side]}"})
        if self.workers > 1:
            prom = self.out / f"prom-{self.side}"
            move_aside(prom)
            prom.mkdir()
            e["PROMETHEUS_MULTIPROC_DIR"] = str(prom)
        return e

    def start(self, config):
        for k in ("proxy", "rec", "sink", "arec", "grec"):
            free_port(self.p[k])
        for f in (f"cb-{self.side}.jsonl", f"guard-{self.side}.jsonl"):
            (self.out / f).write_text("")
        fresh_db(self.side, self.db)
        py = str(VENV / "bin" / "python")
        rec = start_bg([py, "-I", str(REC), str(self.p["rec"]), "https://api.openai.com", str(self.out / f"wire-{self.side}.jsonl")],
                       {"PATH": "/usr/bin:/bin"}, str(self.cwd), self.out / f"recorder-{self.side}.out")
        sink = start_bg([py, "-I", str(RIG / "sink.py"), str(self.p["sink"]), str(self.out / f"sink-{self.side}.jsonl")],
                        {"PATH": "/usr/bin:/bin"}, str(self.cwd), self.out / f"sink-{self.side}.out")
        arec = start_bg([py, "-I", str(REC), str(self.p["arec"]), "https://api.anthropic.com", str(self.out / f"awire-{self.side}.jsonl")],
                        {"PATH": "/usr/bin:/bin"}, str(self.cwd), self.out / f"arecorder-{self.side}.out")
        grec = start_bg([py, "-I", str(REC), str(self.p["grec"]), "https://generativelanguage.googleapis.com", str(self.out / f"gwire-{self.side}.jsonl")],
                        {"PATH": "/usr/bin:/bin"}, str(self.cwd), self.out / f"grecorder-{self.side}.out")
        self.procs += [rec, sink, arec, grec]
        assert wait_listen(self.p["rec"], rec) and wait_listen(self.p["sink"], sink), "aux bind failed"
        assert wait_listen(self.p["arec"], arec) and wait_listen(self.p["grec"], grec), "provider recorder bind failed"
        if CELL_SETTINGS[self.cell].get("gg"):
            free_port(self.p["gg"])
            gg = start_bg([py, "-I", str(RIG / "gg_server.py"), str(self.p["gg"]), str(self.out / f"gg-{self.side}.jsonl")],
                          {"PATH": "/usr/bin:/bin"}, str(self.cwd), self.out / f"gg-{self.side}.out")
            self.procs.append(gg)
            assert wait_listen(self.p["gg"], gg), "gg bind failed"
        if CELL_SETTINGS[self.cell].get("akto"):
            from urllib.parse import urlsplit
            free_port(self.p["akrec"])
            up = urlsplit(dotenv(("AKTO_GUARDRAIL_API_BASE",))["AKTO_GUARDRAIL_API_BASE"])
            ak = start_bg([py, "-I", str(REC), str(self.p["akrec"]), f"{up.scheme}://{up.netloc}", str(self.out / f"akwire-{self.side}.jsonl")],
                          {"PATH": "/usr/bin:/bin"}, str(self.cwd), self.out / f"akrecorder-{self.side}.out")
            self.procs.append(ak)
            assert wait_listen(self.p["akrec"], ak), "akto recorder bind failed"
        env = self.env()
        probe = subprocess.run(
            [py, "-c", "import litellm,os,subprocess; print(litellm.__file__); "
             "import litellm.litellm_core_utils.redact_messages as m; print('head_symbol', hasattr(m,'is_redacted_no_log_call')); "
             "print('git', subprocess.run(['git','-C',os.path.dirname(os.path.dirname(litellm.__file__)),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip())"],
            env=env, cwd=str(self.cwd), capture_output=True, text=True)
        (self.out / f"tree-{self.side}.txt").write_text(f"cwd={self.cwd}\n{probe.stdout}{probe.stderr[-500:]}")
        loaded = probe.stdout.splitlines()[0] if probe.stdout else ""
        assert loaded.startswith(str(self.tree) + "/"), f"{self.side} loaded {loaded!r}"
        assert f"git {SHAS[self.side]}" in probe.stdout, f"{self.side} tree not at pinned sha: {probe.stdout!r}"
        cmd = [str(VENV / "bin" / "litellm"), "--config", str(config), "--port", str(self.p["proxy"])]
        if self.workers > 1:
            cmd += ["--num_workers", str(self.workers)]
        if CELL_SETTINGS[self.cell].get("collector"):
            free_port(COLLECTOR_PORTS[self.side])
            cenv = {**env, "CONFIG_FILE_PATH": str(config), "LITELLM_JOB_ROLE": "collector"}
            cenv.pop("LITELLM_COLLECTOR_ENABLED", None)
            col = start_bg([py, "-m", "litellm.proxy.collector", "--address", f"tcp://127.0.0.1:{COLLECTOR_PORTS[self.side]}"],
                           cenv, str(self.cwd), self.out / f"collector-{self.side}.log")
            self.procs.append(col)
            assert wait_listen(COLLECTOR_PORTS[self.side], col, tries=2400), f"{self.side} collector did not listen"
            log(self.side, "collector pid", col.pid)
        proxy = start_bg(cmd, env, str(self.cwd), self.out / f"proxy-{self.side}.log")
        self.procs.append(proxy)
        self.proxy = proxy
        log(self.side, "proxy pid", proxy.pid, "tree", loaded)

    def ready(self, deadline):
        while time.time() < deadline:
            if self.proxy.poll() is not None:
                return False
            try:
                r = httpx.get(self.base_url + "/health/readiness", timeout=5)
                if r.status_code == 200 and r.json().get("db") == "connected":
                    return True
            except Exception:
                pass
            time.sleep(2)
        return False

    def stop(self):
        for p in self.procs:  # only the process groups this rig started
            try:
                kill_pids(p.pid)
            except Exception:
                pass
        self.procs = []
        for k in ("proxy", "rec", "sink", "arec", "grec", "gg", "akrec"):
            free_port(self.p[k])

    def key(self, alias, extra=None):
        r = httpx.post(self.base_url + "/key/generate", headers={"Authorization": f"Bearer {self.master}"},
                       json={"key_alias": alias, **(extra or {})}, timeout=60)
        r.raise_for_status()
        return r.json()["key"]


PROMPT = "PRM_{tag}_END. Spell the word pineapple backwards in uppercase letters, with no spaces and nothing else."
TOOLS = [{"type": "function", "function": {"name": "lookup_weather", "description": "TOOLDESC_{tag}_END weather lookup",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
LONG = "PRM_{tag}_END " + " ".join(["The quick brown fox jumps over the lazy dog near the quiet river bank."] * 25)
HDR_REDACT = {"x-litellm-enable-message-redaction": "true"}
VS_ID = json.loads((RIG / "vs" / "store.json").read_text())["vector_store_id"] if (RIG / "vs" / "store.json").exists() else ""
KEY_EXTRA = {n: {"metadata": {"allow_client_message_redaction_opt_out": True}} for n in ("o1", "o2", "o3", "o4", "o5")}
_KD = {"k01": ["datadog"], "k02": ["datadog"], "k03": ["datadog", 123], "k04": ["datadog", 123], "k05": ["Datadog", " langfuse "],
       "k06": ["datadog"], "k07": ["datadog", 123], "k08": ["datadog"], "k09": ["datadog"], "k10": ["datadog", None],
       "k11": ["datadog", 123], "k12": ["datadog", 123], "g13": ["datadog"], "g14": ["datadog", 123], "w08": ["datadog"],
       "w09": ["datadog", 123]}
# round 7 (d208bd063d2 keeps a key list's string entries on the shadow when the list also holds other values)
_NEST = ["datadog", ["x"], {"y": 1}, None]
MIX = ["datadog", 123, None, ["langfuse"], {"name": "langfuse"}, 2.5, True]
_KD.update({
    "m01": ["datadog", 1.5], "m02": ["datadog", True], "m03": ["datadog", ["langfuse"]],
    "m04": ["datadog", {"name": "langfuse"}], "m05": [123, None, ["generic_api"], {"a": 1}, "datadog"],
    "m06": [123, None], "m07": [" DataDog ", 7, "Langfuse"], "m08": ["datadog", None, "langfuse"],
    "m09": [["datadog"]], "m10": [{"datadog": True}], "m11": ["generic_api", 5], "m12": [*range(1000), "datadog"],
    "m13": _NEST, "m14": _NEST, "m15": _NEST, "m16": _NEST,
    "m17": MIX, "m18": MIX, "m19": MIX, "m20": MIX, "m21": MIX, "m22": MIX, "m23": MIX, "m24": MIX,
    "m25": ["otel", 9], "m26": ["langfuse", False, "prometheus"], "m27": ["datadog", 3],
    "m28": [0, "GENERIC_API", "datadog"], "m29": [{"a": ["datadog"]}, "langfuse"], "m30": ["z" * 5000, 1, "datadog"],
    "g15": MIX, "g16": MIX, "g17": MIX,
})
KEY_EXTRA.update({n: {"metadata": {"litellm_disabled_callbacks": v}} for n, v in _KD.items()})
OPT_OUT = {"litellm-disable-message-redaction": "true"}
DCB = "x-litellm-disable-callbacks"
TENANT = {"x-tenant-id": "t1-tenant"}


def PLANT(tag):
    return {"custom_llm_provider": f"PRM_{tag}_END", "provider_response_model": f"PRM_{tag}_END", "litellm_call_id": f"PRM_{tag}_END",
            "_response_ms": f"PRM_{tag}_END", "callback_duration_ms": f"PRM_{tag}_END", "region_name": f"PRM_{tag}_END"}


def scenarios():
    """name -> (path, body(tag), extra headers, stream)."""
    def chat(model, nolog=None, stream=False, extra=None):
        def b(tag):
            d = {"model": model, "messages": [{"role": "user", "content": PROMPT.format(tag=tag)}], "max_tokens": 20}
            if stream:
                d["stream"] = True
            if nolog is not None:
                d["no-log"] = nolog
            d.update(extra(tag) if callable(extra) else (extra or {}))
            return d
        return b

    def nolog_of(nolog):
        return {} if nolog is None else {"no-log": nolog}

    def msgs(stream=False, nolog=True):
        return lambda tag: {"model": "claude-haiku", "max_tokens": 30, "stream": stream,
                            "messages": [{"role": "user", "content": PROMPT.format(tag=tag)}], **nolog_of(nolog)}

    def resp(nolog=True):
        return lambda tag: {"model": "gpt-mini", "input": PROMPT.format(tag=tag), "max_output_tokens": 20, **nolog_of(nolog)}

    def emb(nolog=True):
        return lambda tag: {"model": "embed-small", "input": PROMPT.format(tag=tag), **nolog_of(nolog)}

    def textc(nolog=True):
        return lambda tag: {"model": "gpt-mini", "prompt": PROMPT.format(tag=tag), "max_tokens": 20, **nolog_of(nolog)}

    def gem(nolog=True):
        return lambda tag: {"contents": [{"role": "user", "parts": [{"text": PROMPT.format(tag=tag)}]}], **nolog_of(nolog)}

    def lab(fn, value):
        return lambda tag: {**fn(tag), "metadata": {"lpr_label": value.format(tag=tag)}}

    def silent_resp(tag, nolog, model):
        d = {"model": model, "input": PROMPT.format(tag=tag), "max_output_tokens": 60,
             "instructions": "SYS_" + tag + "_END call the tool with city PRMCITY" + tag,
             "tools": [{"type": "function", "name": "lookup_weather", "description": "TOOLDESC_" + tag + "_END weather lookup",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
             "tool_choice": "required"}
        if nolog is not None:
            d["no-log"] = nolog
        return d

    def vsq(nolog):
        def b(tag):
            d = {"model": "gpt-mini", "max_tokens": 30, "vector_store_ids": [VS_ID],
                 "messages": [{"role": "user", "content": "PRM_" + tag + "_END What is the lighthouse keeper's code word?"}]}
            if nolog is not None:
                d["no-log"] = nolog
            return d
        return b

    C, M, R, E, T = "/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/embeddings", "/v1/completions"
    G = "/v1beta/models/gem-flash:generateContent"
    GS = "/v1beta/models/gem-slow:generateContent"
    return {
        "s01": (C, chat("gpt-mini"), {}, False),
        "s02": (C, chat("gpt-mini", True), {}, False),
        "s03": (C, chat("gpt-mini", True, True), {}, True),
        "s04": (C, chat("gpt-mini", None, True), {}, True),
        "s05": (C, chat("gpt-mini"), HDR_REDACT, False),
        "s06": (M, msgs(False), {}, False),
        "s07": (M, msgs(True), {}, True),
        "s08": (R, resp(), {}, False),
        "s09": (E, emb(), {}, False),
        "s10": (T, textc(), {}, False),
        "s11": (C, chat("gpt-bad", True), {}, False),
        "s12": (C, chat("gpt-bad"), {}, False),
        "s13": (C, chat("gpt-bad"), HDR_REDACT, False),
        "s14": (C, chat("fb-primary", True), {}, False),
        "s15": (C, chat("gpt-mini", True), {"x-litellm-disable-callbacks": "generic_api"}, False),
        "s16": (C, chat("gpt-mini", True, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " BLOCKME"}]}), {}, False),
        "s17": (G, gem(), {}, False),
        "s18": (C, chat("gpt-mini", True, extra=lambda tag: {"tools": json.loads(json.dumps(TOOLS).replace("{tag}", tag))}), {}, False),
        "s19": (C, chat("gpt-mini", False), {}, False),
        "s20": (C, chat("gpt-mini", None, True), HDR_REDACT, True),
        "s21": (M, msgs(False, None), HDR_REDACT, False),
        "s22": (R, resp(None), HDR_REDACT, False),
        "s23": (E, emb(None), HDR_REDACT, False),
        "s24": (T, textc(None), HDR_REDACT, False),
        "s25": (G, gem(None), HDR_REDACT, False),
        "s26": (C, chat("fb-primary"), HDR_REDACT, False),
        "s27": (C, chat("gpt-mini", True), {"x-litellm-disable-callbacks": "lpr_cb.handler"}, False),
        "s28": (C, chat("gpt-silent", True), {}, False),
        "s29": (R, lambda tag: {**resp()(tag), "model": "gpt-silent"}, {}, False),
        "s32": (C, chat("gpt-silent"), HDR_REDACT, False),
        "s31": (R, lambda tag: {**resp(None)(tag), "model": "gpt-silent"}, HDR_REDACT, False),
        "s33": (C, chat("smart-router", True, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " LITELLM ESCALATE"}]}), {}, False),
        "s34": (C, chat("smart-router", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " LITELLM ESCALATE"}]}), HDR_REDACT, False),
        "s35": (C, chat("smart-router", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " LITELLM ESCALATE"}]}), {}, False),
        "s37": (C, chat("gpt-mini"), {"x-litellm-disable-callbacks": "lpr_cb.handler"}, False),
        "s40": (C, chat("gpt-mini", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " BLOCKME"}]}), HDR_REDACT, False),
        "s41": (C, chat("gpt-mini", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " BLOCKME"}]}), {}, False),
        "s42": ("/anthropic/v1/messages", lambda tag: {**msgs(False)(tag), "model": "claude-haiku-4-5"}, {"anthropic-version": "2023-06-01"}, False),
        "s43": ("/anthropic/v1/messages", lambda tag: {**msgs(False, None)(tag), "model": "claude-haiku-4-5"}, {"anthropic-version": "2023-06-01"}, False),
        "s44": (G, lambda tag: {**gem()(tag), "systemInstruction": {"parts": [{"text": "SYS_" + tag + "_END be brief"}]}}, {}, False),
        "s45": (G, lambda tag: {**gem(None)(tag), "systemInstruction": {"parts": [{"text": "SYS_" + tag + "_END be brief"}]}}, HDR_REDACT, False),
        "s46": (C, chat("gpt-mini", True, extra=lambda tag: {"metadata": {"lpr_caller": "CALLERMD_" + tag + "_END"}}), {}, False),
        "s47": (C, chat("gpt-mini", None, extra=lambda tag: {"metadata": {"lpr_caller": "CALLERMD_" + tag + "_END"}}), HDR_REDACT, False),
        # failure: slow upstream (provider billed), each route, no-log and header twin
        "e01": (C, chat("slow-up", True), {}, False),
        "e02": (C, chat("slow-up"), HDR_REDACT, False),
        "e03": (C, chat("slow-up"), {}, False),
        "e04": (R, lambda tag: {**resp()(tag), "model": "slow-up"}, {}, False),
        "e05": (R, lambda tag: {**resp(None)(tag), "model": "slow-up"}, HDR_REDACT, False),
        "e06": (M, lambda tag: {**msgs(False)(tag), "model": "slow-up", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "e07": (M, lambda tag: {**msgs(False, None)(tag), "model": "slow-up", "system": "SYS_" + tag + "_END be brief"}, HDR_REDACT, False),
        "e08": (T, lambda tag: {**textc()(tag), "model": "slow-up"}, {}, False),
        "e09": (T, lambda tag: {**textc(None)(tag), "model": "slow-up"}, HDR_REDACT, False),
        "e10": (E, lambda tag: {**emb()(tag), "model": "slow-embed"}, {}, False),
        "e11": (E, lambda tag: {**emb(None)(tag), "model": "slow-embed"}, HDR_REDACT, False),
        "e12": (GS, gem(), {}, False),
        "e13": (GS, gem(None), HDR_REDACT, False),
        "e14": (C, chat("slow-up", True, True), {}, True),
        "e15": (C, chat("slow-up", None, True), HDR_REDACT, True),
        "e16": (R, lambda tag: {**resp()(tag), "model": "gpt-bad"}, {}, False),
        "e17": (R, lambda tag: {**resp(None)(tag), "model": "gpt-bad"}, HDR_REDACT, False),
        "e18": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-bad"}, {}, False),
        "e19": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-bad"}, HDR_REDACT, False),
        "e20": (C, chat("gpt-bad", True, True), {}, True),
        "e21": (E, lambda tag: {"model": "slow-embed", "input": [LONG.format(tag=tag), LONG.format(tag=tag)], "no-log": True}, {}, False),
        "e22": (E, lambda tag: {"model": "slow-embed", "input": [LONG.format(tag=tag), LONG.format(tag=tag)]}, HDR_REDACT, False),
        "e23": (GS, lambda tag: {"contents": [{"role": "user", "parts": [{"text": LONG.format(tag=tag)}]}], "no-log": True}, {}, False),
        "e24": (GS, lambda tag: {"contents": [{"role": "user", "parts": [{"text": LONG.format(tag=tag)}]}]}, HDR_REDACT, False),
        "e25": (GS, lambda tag: {"contents": [{"role": "user", "parts": [{"text": LONG.format(tag=tag)}]}]}, {}, False),
        "e26": (R, lambda tag: {"model": "slow-up", "input": [{"role": "user", "content": LONG.format(tag=tag)}], "max_output_tokens": 20, "no-log": True}, {}, False),
        "e27": (R, lambda tag: {"model": "slow-up", "input": [{"role": "user", "content": LONG.format(tag=tag)}], "max_output_tokens": 20}, HDR_REDACT, False),
        "e28": (T, lambda tag: {"model": "slow-up", "prompt": LONG.format(tag=tag), "max_tokens": 20, "no-log": True}, {}, False),
        "e29": (T, lambda tag: {"model": "slow-up", "prompt": LONG.format(tag=tag), "max_tokens": 20}, HDR_REDACT, False),
        "e30": (R, lambda tag: {"model": "slow-up", "input": LONG.format(tag=tag), "max_output_tokens": 20, "no-log": True}, {}, False),
        "e31": (R, lambda tag: {"model": "slow-up", "input": LONG.format(tag=tag), "max_output_tokens": 20}, HDR_REDACT, False),
        "e32": (E, lambda tag: {"model": "slow-embed", "input": LONG.format(tag=tag), "no-log": True}, {}, False),
        "e33": (E, lambda tag: {"model": "slow-embed", "input": LONG.format(tag=tag)}, HDR_REDACT, False),
        "e34": (M, lambda tag: {"model": "slow-up", "max_tokens": 30, "system": "SYS_" + tag + "_END " + LONG.format(tag=tag),
                                "messages": [{"role": "user", "content": LONG.format(tag=tag)}], "no-log": True}, {}, False),
        "e35": (M, lambda tag: {"model": "slow-up", "max_tokens": 30, "system": "SYS_" + tag + "_END " + LONG.format(tag=tag),
                                "messages": [{"role": "user", "content": LONG.format(tag=tag)}]}, HDR_REDACT, False),
        "e36": (C, lambda tag: {"model": "slow-up", "max_tokens": 20, "messages": [{"role": "user", "content": LONG.format(tag=tag)}], "no-log": True}, {}, False),
        "e37": (C, lambda tag: {"model": "slow-up", "max_tokens": 20, "messages": [{"role": "user", "content": LONG.format(tag=tag)}]}, HDR_REDACT, False),
        # Prometheus metadata label from caller metadata (promlab cells): success and failure, no-log and twin
        "p01": (C, lab(chat("gpt-mini", True), "lab-{tag}"), {}, False),
        "p02": (C, lab(chat("gpt-mini"), "lab-{tag}"), HDR_REDACT, False),
        "p03": (C, lab(chat("gpt-bad", True), "lab-{tag}"), {}, False),
        "p04": (C, lab(chat("gpt-bad"), "lab-{tag}"), HDR_REDACT, False),
        "p05": (C, lab(chat("slow-up", True), "lab-{tag}"), {}, False),
        "p06": (C, lab(chat("slow-up"), "lab-{tag}"), HDR_REDACT, False),
        "p07": (C, lab(chat("gpt-mini", True, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " BLOCKME"}]}), "lab-{tag}"), {}, False),
        "p08": (C, lab(chat("gpt-mini", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " BLOCKME"}]}), "lab-{tag}"), HDR_REDACT, False),
        "p09": (C, lab(chat("gpt-mini"), "lab-{tag}"), {}, False),
        "p10": (C, lab(chat("gpt-bad"), "lab-{tag}"), {}, False),
        # silent-model shadow of a /v1/responses no-log request with instructions, a tool and a forced tool call
        "s48": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {}, False),
        "s49": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), HDR_REDACT, False),
        "s50": (R, lambda tag: silent_resp(tag, True, "gpt-mini"), {}, False),
        "s51": (C, lambda tag: {**chat("gpt-silent", True)(tag), "messages": [{"role": "system", "content": "SYS_" + tag + "_END be brief"},
                                                                        {"role": "user", "content": PROMPT.format(tag=tag)}]}, {}, False),
        "s52": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "s53": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, HDR_REDACT, False),
        # round 4: generic mirror (aresponses, anthropic_messages) shadow cells at the pinned head
        "s54": (M, lambda tag: {**msgs(True)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {}, True),
        "s70": (M, lambda tag: {**msgs(True, None)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, HDR_REDACT, True),
        "s55": (R, lambda tag: silent_resp(tag, True, "gpt-silent-bad"), {}, False),
        "s67": (R, lambda tag: silent_resp(tag, None, "gpt-silent-bad"), HDR_REDACT, False),
        "s56": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-bad", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "s66": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent-bad", "system": "SYS_" + tag + "_END be brief"}, HDR_REDACT, False),
        "s57": (R, lambda tag: {**silent_resp(tag, True, "gpt-silent"), "stream": True}, {}, True),
        "s71": (R, lambda tag: {**silent_resp(tag, None, "gpt-silent"), "stream": True}, HDR_REDACT, True),
        "s58": (R, lambda tag: silent_resp(tag, True, "gpt-silent2"), {}, False),
        "s72": (R, lambda tag: silent_resp(tag, None, "gpt-silent2"), HDR_REDACT, False),
        "s59": (M, lambda tag: {**msgs(False)(tag), "model": "claude-silent", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "s73": (M, lambda tag: {**msgs(False, None)(tag), "model": "claude-silent", "system": "SYS_" + tag + "_END be brief"}, HDR_REDACT, False),
        "s60": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {}, False),
        "s61": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "s62": (R, lambda tag: silent_resp(tag, True, "gpt-silent-slow"), {}, False),
        "s74": (R, lambda tag: silent_resp(tag, None, "gpt-silent-slow"), HDR_REDACT, False),
        "s63": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-slow", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "s75": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent-slow", "system": "SYS_" + tag + "_END be brief"}, HDR_REDACT, False),
        "s64": (R, lambda tag: silent_resp(tag, False, "gpt-silent"), {}, False),
        "s65": (R, lambda tag: {**silent_resp(tag, None, "gpt-silent"), "no-log": "true"}, {}, False),
        "s68": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "tool_choice": {"type": "any"},
                                "tools": [{"name": "lookup_weather", "description": "TOOLDESC_" + tag + "_END weather lookup",
                                           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}, {}, False),
        "s76": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent", "tool_choice": {"type": "any"},
                                "tools": [{"name": "lookup_weather", "description": "TOOLDESC_" + tag + "_END weather lookup",
                                           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}, HDR_REDACT, False),
        "s69": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "metadata": {"user_id": "CALLERMD_" + tag + "_END"}}, {}, False),
        # client redaction opt-out on a key that allows it: header form, body metadata.headers form, /v1/messages
        # litellm_metadata.headers form, and the header twin with the opt-out (control: twin logs raw)
        "o1": (C, chat("gpt-mini", True), OPT_OUT, False),
        "o2": (C, chat("gpt-mini", True, extra=lambda tag: {"metadata": {"headers": OPT_OUT}}), {}, False),
        "o3": (M, lambda tag: {**msgs(False)(tag), "litellm_metadata": {"headers": OPT_OUT}}, {}, False),
        "o4": (C, chat("gpt-mini", None), {**HDR_REDACT, **OPT_OUT}, False),
        "o5": (M, msgs(False), OPT_OUT, False),
        # text to speech: a result type perform_redaction cannot redact (spend row cost and id)
        "i01": ("/v1/audio/speech", lambda tag: {"model": "tts-small", "input": "PRM_" + tag + "_END hello", "voice": "alloy", "no-log": True}, {}, False),
        "i02": ("/v1/audio/speech", lambda tag: {"model": "tts-small", "input": "PRM_" + tag + "_END hello", "voice": "alloy"}, HDR_REDACT, False),
        # deployment budget (router budget limiter, a v1 CustomLogger): no-log calls, then plain calls
        "b01": (C, chat("gpt-budget", True), {}, False),
        "b02": (C, chat("gpt-budget", True), {}, False),
        "b03": (C, chat("gpt-budget", True), {}, False),
        "b04": (C, chat("gpt-budget"), {}, False),
        "b05": (C, chat("gpt-budget"), {}, False),
        # vector store cell: the pre-call hook searches the store with the last user message
        "v01": (C, vsq(True), {}, False),
        "v02": (C, vsq(None), HDR_REDACT, False),
        "v03": (C, vsq(None), {}, False),
        # content filter cell: BLOCK keyword, MASK keyword
        "c01": (C, chat("gpt-mini", True, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " zebracrossing"}]}), {}, False),
        "c02": (C, chat("gpt-mini", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " zebracrossing"}]}), HDR_REDACT, False),
        "c03": (C, chat("gpt-mini", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " zebracrossing"}]}), {}, False),
        "c04": (C, chat("gpt-mini", True, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " tangerine"}]}), {}, False),
        "c05": (C, chat("gpt-mini", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " tangerine"}]}), HDR_REDACT, False),
        "c06": (C, chat("gpt-mini", None, extra=lambda tag: {"messages": [{"role": "user", "content": PROMPT.format(tag=tag) + " tangerine"}]}), {}, False),
        # round 5: x-litellm-disable-callbacks on the silent-model shadow (e1b491a9e87 _redacted_no_log_marker)
        "h00": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {}, False),
        "h50": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "h01": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api"}, False),
        "h02": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {**HDR_REDACT, DCB: "generic_api"}, False),
        "h03": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "h04": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {**HDR_REDACT, DCB: "generic_api"}, False),
        "h05": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "opentelemetry"}, False),
        "h06": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "prometheus"}, False),
        "h07": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api, opentelemetry,prometheus"}, False),
        "h08": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "Generic_API"}, False),
        "h09": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: ""}, False),
        "h10": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "z" * 5000}, False),
        "h11": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), [(DCB, "generic_api"), (DCB, "opentelemetry")], False),
        "h12": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {DCB: "generic_api"}, False),
        "h13": (R, lambda tag: {**silent_resp(tag, True, "gpt-silent"), "stream": True}, {DCB: "generic_api"}, True),
        "h14": (R, lambda tag: silent_resp(tag, True, "gpt-silent2"), {DCB: "generic_api"}, False),
        "h15": (M, lambda tag: {**msgs(False)(tag), "model": "claude-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "h16": (R, lambda tag: silent_resp(tag, True, "gpt-silent-bad"), {DCB: "generic_api"}, False),
        "h17": (C, chat("gpt-silent", True), {DCB: "generic_api"}, False),
        "h18": (C, chat("gpt-silent"), {**HDR_REDACT, DCB: "generic_api"}, False),
        "h19": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "langfuse"}, False),
        "h20": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {"X-LiteLLM-Disable-Callbacks": "generic_api"}, False),
        "h21": (M, lambda tag: {**msgs(True)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, True),
        "h22": (R, lambda tag: silent_resp(tag, True, "gpt-silent-slow"), {DCB: "generic_api"}, False),
        "h23": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-bad", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "h24": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "otel"}, False),
        "h25": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {}, False),
        # client-planted metadata.hidden_params and x-litellm-call-id (values e1b491a9e87 now keeps for no-log)
        "q01": (C, chat("gpt-bad", True, extra=lambda tag: {"metadata": {"hidden_params": PLANT(tag)}}), {}, False),
        "q02": (M, lambda tag: {**msgs(False)(tag), "metadata": {"hidden_params": PLANT(tag)}}, {}, False),
        "q03": (C, chat("gpt-mini", True), {"x-litellm-call-id": "PRM_{tag}_END"}, False),
        "q04": (C, chat("gpt-bad", None, extra=lambda tag: {"metadata": {"hidden_params": PLANT(tag)}}), HDR_REDACT, False),
        "q05": (C, chat("gpt-mini", True, extra=lambda tag: {"metadata": {"hidden_params": PLANT(tag)}}), {}, False),
        # generic guardrail API post_call on the primary and on the shadow deployment; x-tenant-id is allowlisted
        "g01": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, False),
        "g02": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg"}, TENANT, False),
        "g03": (R, lambda tag: {**resp(None)(tag), "model": "gpt-silent-gg"}, {**HDR_REDACT, DCB: "generic_api", **TENANT}, False),
        "g04": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, False),
        "g05": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-gg"}, TENANT, False),
        "g06": (C, chat("gpt-silent-gg", True), {DCB: "generic_api", **TENANT}, False),
        "g07": (R, lambda tag: {**resp(None)(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, False),
        "g08": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg"}, {DCB: "", **TENANT}, False),
        "g09": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg", "stream": True}, {DCB: "generic_api", **TENANT}, True),
        "g10": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent-gg"}, {**HDR_REDACT, DCB: "generic_api", **TENANT}, False),
        # round 6 (6981703eec7: the shadow gets litellm_disabled_callbacks, proxy_server_request body-only)
        "g11": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api, datadog", **TENANT}, False),
        "g12": (M, lambda tag: {**msgs(True)(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, True),
        "g13": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, False),
        "g14": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, False),
        # Akto post_call guardrail on the silent primary and on its shadow (real Akto tenant behind a recorder)
        "a01": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-ak"}, {DCB: "generic_api", **TENANT}, False),
        "a02": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-ak"}, TENANT, False),
        "a03": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-ak"}, {DCB: "generic_api", **TENANT}, False),
        "a04": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-ak"}, TENANT, False),
        "a05": (R, lambda tag: {**resp(None)(tag), "model": "gpt-silent-ak"}, {**HDR_REDACT, DCB: "generic_api", **TENANT}, False),
        "a06": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-ak", "stream": True}, {DCB: "generic_api", **TENANT}, True),
        "a07": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-ak"}, {DCB: "", **TENANT}, False),
        "a08": (M, lambda tag: {**msgs(False, None)(tag), "model": "gpt-silent-ak"}, {DCB: "generic_api", **TENANT}, False),
        # key-level litellm_disabled_callbacks (key metadata) merged with the header (KEY_EXTRA)
        "k01": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api"}, False),
        "k02": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {}, False),
        "k03": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api"}, False),
        "k04": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {}, False),
        "k05": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api"}, False),
        "k06": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "k07": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "k08": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {**HDR_REDACT, DCB: "generic_api"}, False),
        "k09": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: ""}, False),
        "k10": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api"}, False),
        "k11": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "k12": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {}, False),
        # shadows on other providers: Anthropic (native and via the Responses bridge) and Gemini, all recorded
        "w01": (R, lambda tag: silent_resp(tag, True, "gpt-silent2"), {DCB: "generic_api"}, False),
        "w02": (M, lambda tag: {**msgs(False)(tag), "model": "claude-silent-c", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "w03": (R, lambda tag: silent_resp(tag, True, "gpt-silent-gem"), {DCB: "generic_api"}, False),
        "w04": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-gem", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "w05": (M, lambda tag: {**msgs(False)(tag), "model": "claude-silent-c", "system": "SYS_" + tag + "_END be brief"}, {}, False),
        "w06": (R, lambda tag: silent_resp(tag, True, "gpt-silent-gem"), {}, False),
        "w07": (M, lambda tag: {**msgs(False, None)(tag), "model": "claude-silent-c", "system": "SYS_" + tag + "_END be brief"}, {**HDR_REDACT, DCB: "generic_api"}, False),
        "w08": (R, lambda tag: silent_resp(tag, True, "gpt-silent2"), {DCB: "generic_api"}, False),
        "w09": (M, lambda tag: {**msgs(False)(tag), "model": "claude-silent-c", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        # hostile header values on the new parse
        "h26": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: ",,generic_api,, ,"}, False),
        "h27": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api,generic_api,GENERIC_API"}, False),
        "h28": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "x," * 1500 + "generic_api"}, False),
        "h29": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: ", ,"}, False),
        # client-sent litellm_disabled_callbacks in the body (blocked from request data), with and without the header
        "q06": (R, lambda tag: {**silent_resp(tag, True, "gpt-silent"), "litellm_disabled_callbacks": ["generic_api"]}, {}, False),
        "q07": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "litellm_disabled_callbacks": ["generic_api"]}, {DCB: "datadog"}, False),
        "q08": (R, lambda tag: {**silent_resp(tag, True, "gpt-silent"), "litellm_disabled_callbacks": "generic_api"}, {DCB: "datadog"}, False),
        "q09": (R, lambda tag: {**silent_resp(tag, True, "gpt-silent"), "metadata": {"litellm_disabled_callbacks": ["generic_api"]}}, {DCB: "datadog"}, False),
        "q10": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "litellm_metadata": {"litellm_disabled_callbacks": ["generic_api"]}}, {DCB: "datadog"}, False),
        "q11": (R, lambda tag: {**silent_resp(tag, True, "gpt-silent"), "litellm_disabled_callbacks": [123, "generic_api"]}, {DCB: "datadog"}, False),
        # round 7: key lists (KEY_EXTRA m01 to m30) that mix strings with numbers, booleans, null, nested lists and objects
        **{n: (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api"}, False)
           for n in ("m01", "m02", "m03", "m04", "m05", "m06", "m07", "m08", "m09", "m10", "m11", "m12",
                     "m25", "m26", "m28", "m29", "m30")},
        "m13": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {}, False),
        "m14": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: ""}, False),
        "m15": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {DCB: "generic_api"}, False),
        "m16": (R, lambda tag: silent_resp(tag, None, "gpt-silent"), {**HDR_REDACT, DCB: "generic_api"}, False),
        "m17": (R, lambda tag: {**silent_resp(tag, True, "gpt-silent"), "stream": True}, {DCB: "generic_api"}, True),
        "m18": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "m19": (M, lambda tag: {**msgs(True)(tag), "model": "gpt-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, True),
        "m20": (M, lambda tag: {**msgs(False)(tag), "model": "claude-silent-c", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "m21": (R, lambda tag: silent_resp(tag, True, "gpt-silent2"), {DCB: "generic_api"}, False),
        "m22": (R, lambda tag: silent_resp(tag, True, "gpt-silent-gem"), {DCB: "generic_api"}, False),
        "m23": (R, lambda tag: silent_resp(tag, True, "gpt-silent-bad"), {DCB: "generic_api"}, False),
        "m24": (M, lambda tag: {**msgs(False)(tag), "model": "claude-silent", "system": "SYS_" + tag + "_END be brief"}, {DCB: "generic_api"}, False),
        "m27": (R, lambda tag: silent_resp(tag, True, "gpt-silent"), {DCB: "generic_api, otel"}, False),
        "g15": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, False),
        "g16": (M, lambda tag: {**msgs(False)(tag), "model": "gpt-silent-gg"}, {DCB: "generic_api", **TENANT}, False),
        "g17": (R, lambda tag: {**resp()(tag), "model": "gpt-silent-gg", "stream": True}, {DCB: "generic_api", **TENANT}, True),
    }


def call(base_url, key, path, body, headers, stream, timeout=120):
    pairs = [("Authorization", f"Bearer {key}"), ("Content-Type", "application/json")]
    if path.startswith("/v1beta"):
        pairs.append(("x-goog-api-key", key))
    h = httpx.Headers(pairs + (list(headers.items()) if isinstance(headers, dict) else list(headers)))
    t0 = time.time()
    try:
        if stream:
            chunks, text = 0, []
            with httpx.stream("POST", base_url + path, headers=h, json=body, timeout=timeout) as r:
                for line in r.iter_lines():
                    if line.strip():
                        chunks += 1
                        text.append(line)
                status, rh = r.status_code, dict(r.headers)
            return {"status": status, "headers": sorted(rh), "call_id": rh.get("x-litellm-call-id"),
                    "chunks": chunks, "answer_has_resp_marker": bool(re.search(r"ELP[A-Z]{2,8}IP", "".join(text).upper())),
                    "body_head": "\n".join(text)[:400], "secs": round(time.time() - t0, 2)}
        r = httpx.post(base_url + path, headers=h, json=body, timeout=timeout)
        try:
            j = r.json()
        except Exception:
            j = r.text[:400]
        return {"status": r.status_code, "headers": sorted(dict(r.headers)), "call_id": r.headers.get("x-litellm-call-id"),
                "answer_has_resp_marker": bool(re.search(r"ELP[A-Z]{2,8}IP", json.dumps(j).upper())), "body": j, "secs": round(time.time() - t0, 2)}
    except Exception as e:
        return {"status": f"EXC {type(e).__name__}: {e}"[:300], "secs": round(time.time() - t0, 2)}


def collect(side_obj, out):
    s = side_obj.side
    res = {}
    q = 'select coalesce(json_agg(row_to_json(t)),\'[]\') from (select * from "LiteLLM_SpendLogs") t'
    r = docker("exec", PG_CONTAINERS[s], "psql", "-U", "llmproxy", "-d", side_obj.db, "-At", "-c", q, check=False)
    try:
        res["spend"] = json.loads(r.stdout or "[]")
    except Exception:
        res["spend"] = {"error": r.stdout[-300:] + r.stderr[-300:]}
    try:
        m = httpx.get(side_obj.base_url + "/metrics", headers={"Authorization": f"Bearer {side_obj.master}"}, timeout=30)
        res["metrics"] = m.text
    except Exception as e:
        res["metrics"] = f"ERR {e}"
    try:
        j = httpx.get(f"http://127.0.0.1:{JAEGER_QUERY}/api/traces", params={"service": side_obj.service, "limit": 3000, "lookback": "2h"}, timeout=60)
        res["jaeger"] = j.json().get("data", [])
    except Exception as e:
        res["jaeger"] = f"ERR {e}"
    (out / f"collected-{s}.json").write_text(json.dumps(res, default=str))
    return res


def _blackhole(port, stop):
    import socket
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen(256)
    s.settimeout(1)
    held = []
    while not stop.is_set():
        try:
            c, _ = s.accept()
            held.append(c)
        except socket.timeout:
            pass
    for c in held:
        c.close()
    s.close()


def start_blackhole():
    import threading
    free_port(BLACKHOLE_PORT)
    stop = threading.Event()
    threading.Thread(target=_blackhole, args=(BLACKHOLE_PORT, stop), daemon=True).start()
    return stop


def boot(cell, workers, side_only=""):
    out = OUT / f"{cell}-{workers}w"
    if side_only:
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob(f"*-{side_only}.*"):
            f.unlink()
    else:
        move_aside(out)
        out.mkdir(parents=True)
    creds = dotenv(ENV_KEYS)
    master = f"sk-{NS}-" + secrets.token_hex(16)
    (out / ".master").write_text(master)
    os.chmod(out / ".master", 0o600)
    config = write_config(cell)
    shutil.copy(config, out / "config.yaml")
    ensure_infra()
    sides = {s: Side(s, cell, out, creds, master, workers) for s in ((side_only,) if side_only else ("base", "head"))}
    for so in sides.values():
        so.start(config)
    deadline = time.time() + 1200
    for so in sides.values():
        if not so.ready(deadline):
            log(so.side, "NOT READY; tail:", (out / f"proxy-{so.side}.log").read_text()[-1500:])
            raise SystemExit(2)
    if workers > 1:
        for so in sides.values():
            n = (out / f"proxy-{so.side}.log").read_text().count("Started server process")
            ps = subprocess.run(["/bin/ps", "-o", "pid=,ppid=,command=", "-g", str(so.proxy.pid)],
                                capture_output=True, text=True).stdout.splitlines()
            spawned = [l for l in ps if "spawn_main" in l and "resource_tracker" not in l]
            (out / f"workers-{so.side}.txt").write_text("\n".join(ps) + f"\nstarted_lines={n} spawned={len(spawned)}\n")
            log(so.side, "workers started (log lines):", n, "spawned worker processes:", len(spawned))
    for s, so in sides.items():
        pr = httpx.get(f"http://127.0.0.1:{so.p['rec']}/v1/models",
                       headers={"Authorization": f"Bearer {creds['OPENAI_API_KEY']}"}, timeout=60)
        log(s, "recorder upstream probe", pr.status_code)
        assert pr.status_code == 200, "recorder cannot reach the provider"
        pa = httpx.get(f"http://127.0.0.1:{so.p['arec']}/v1/models",
                       headers={"x-api-key": creds["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}, timeout=60)
        pg = httpx.get(f"http://127.0.0.1:{so.p['grec']}/v1beta/models", headers={"x-goog-api-key": creds["GEMINI_API_KEY"]}, timeout=60)
        log(s, "anthropic recorder probe", pa.status_code, "gemini recorder probe", pg.status_code)
        assert pa.status_code == 200 and pg.status_code == 200, "provider recorder cannot reach the provider"
    return out, creds, sides


def run_cell(cell, workers, reps, only, side_only="", concurrency=1):
    bh_stop = start_blackhole()
    sides = {}
    try:
        out, creds, sides = boot(cell, workers, side_only)
        scen = scenarios()
        names = [n for n in (only or scen) if n in scen]
        keys = {s: {} for s in sides}
        for n in names:
            alias = f"{cell}{workers}w-{n}"
            for s, so in sides.items():
                keys[s][n] = so.key(alias, KEY_EXTRA.get(n))
        results = {s: {} for s in sides}
        for n in names:
            path, body_fn, hdrs, stream = scen[n]
            if n.startswith("b"):
                time.sleep(4)  # let the budget limiter's success callback record the previous call
            tag = f"{n}{cell}{workers}w"
            body = body_fn(tag)
            if isinstance(hdrs, dict):
                hdrs = {k: v.replace("{tag}", tag) if isinstance(v, str) else v for k, v in hdrs.items()}
            if concurrency > 1:
                for s, so in sides.items():
                    with ThreadPoolExecutor(concurrency) as ex:
                        rs = list(ex.map(lambda _i: call(so.base_url, keys[s][n], path, body, hdrs, stream), range(reps)))
                    results[s].setdefault(n, []).extend(rs)
            else:
                for _rep in range(reps):
                    with ThreadPoolExecutor(len(sides)) as ex:
                        futs = {s: ex.submit(call, so.base_url, keys[s][n], path, body, hdrs, stream) for s, so in sides.items()}
                    for s, f in futs.items():
                        results[s].setdefault(n, []).append(f.result())
            log(n, {s: [x["status"] for x in results[s][n]] for s in sides})
        log("waiting 25s for batch writes and span export")
        time.sleep(25)
        for s, so in sides.items():
            collect(so, out)
            (out / f"client-{s}.json").write_text(json.dumps(results[s], default=str, indent=1))
    finally:
        for so in sides.values():
            so.stop()
        bh_stop.set()
        log("stopped", cell)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--scen", default="")
    ap.add_argument("--side", default="")
    ap.add_argument("--concurrency", type=int, default=1)
    a = ap.parse_args()
    run_cell(a.cell, a.workers, a.reps, [x for x in a.scen.split(",") if x], side_only=a.side, concurrency=a.concurrency)
