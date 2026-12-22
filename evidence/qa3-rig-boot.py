"""Boot one QA proxy from a frozen tree on the Mac. Usage: boot.py <name> <leg> <mode> <port> <redis_port> <db> [workers]

mode: R = no_log_mode redact + OTel v2, U = no_log_mode unset + OTel v2, L = redact + legacy OTel + legacy s3 logger,
G = redact + global_disable_no_log_param, X = no_log_mode Redact (invalid value), E = redact + raw request logging +
s3_v2 + spend ledger + Gemini, C = redact + spend-log collector sidecar (LITELLM_COLLECTOR_ENABLED) + content filter.
The same mode lines go to both legs; the base tree has no no_log_mode of its own.
"""

import os
import shutil
import subprocess
import sys
import time
import urllib.request

RIG = "$HOME/rigs/lit11195/stamp/qa3/rig"
S = "$SCRATCH/qa3r"
SEC = f"{S}/sec"
RUN = f"{S}/run"
PY = "$HOME/wt/lit11195/.venv/bin/python"
PRISMA_GEN = f"{S}/prismagen"
TREES = {"base": "$HOME/wt/lit11195-qa-b3", "head": "$HOME/wt/lit11195-qa-h3"}
PINS = {"base": "54648499a115df1eb7c1a8bcd01fa24456fcf2c6", "head": "4faab94c88ab3eab7f2161e5438517c207a6a7ab"}
COLLECTOR_PORTS = {"base": "29350", "head": "29351"}
WANTED = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_LICENSE")

CONFIG = """model_list:
  - model_name: gpt-mini
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}}
  - model_name: gpt-badkey
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/QA_BAD_OPENAI_KEY}}
  - model_name: haiku
    litellm_params: {{model: anthropic/claude-haiku-5-5, api_key: os.environ/ANTHROPIC_API_KEY}}
  - model_name: embed-small
    litellm_params: {{model: openai/text-embedding-3-small, api_key: os.environ/OPENAI_API_KEY}}
  - model_name: gpt-mini-fwd
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, api_base: "http://127.0.0.1:29320/v1"}}
  - model_name: gpt-badkey-1
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/QA_BAD_OPENAI_KEY}}
  - model_name: gpt-badkey-2
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/QA_BAD_OPENAI_KEY}}
  - model_name: gpt-badkey-3
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/QA_BAD_OPENAI_KEY}}
  - model_name: gpt-badkey-4
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/QA_BAD_OPENAI_KEY}}
  - model_name: haiku-badkey-1
    litellm_params: {{model: anthropic/claude-haiku-5-5, api_key: os.environ/QA_BAD_OPENAI_KEY}}
  - model_name: haiku-badkey-2
    litellm_params: {{model: anthropic/claude-haiku-5-5, api_key: os.environ/QA_BAD_OPENAI_KEY}}
  - model_name: gpt-slow-1
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, timeout: 2}}
  - model_name: gpt-slow-2
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, timeout: 2}}
  - model_name: smart-router
    litellm_params:
      model: auto_router/complexity_router
      complexity_router_config:
        tiers: {{SIMPLE: ["gpt-mini"], REASONING: ["haiku"]}}
        session_affinity: false
        keyword_tier_rules: [{{keywords: ["deploy to k8s"], tier: REASONING}}]
litellm_settings:
  callbacks: [{callbacks}]
{mode_lines}router_settings:
  redis_host: 127.0.0.1
  redis_port: {redis_port}
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
  coordination_redis: {{host: 127.0.0.1, port: {redis_port}}}
"""
CALLBACKS = {
    "R": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "U": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "L": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "G": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "X": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "E": '"prometheus", "otel", "langfuse", "custom_cb.handler", "s3_v2"',
    "C": '"prometheus", "otel", "custom_cb.handler"',
}
S3_PARAMS = """  s3_callback_params:
    s3_bucket_name: qa3x58679-logs
    s3_path: {name}
    s3_region_name: us-east-1
    s3_endpoint_url: http://127.0.0.1:29430
    s3_aws_access_key_id: os.environ/QA_S3_KEY
    s3_aws_secret_access_key: os.environ/QA_S3_SECRET
"""
MODE_LINES = {
    "R": "  no_log_mode: redact\n",
    "L": "  no_log_mode: redact\n  success_callback: [\"s3\"]\n" + S3_PARAMS,
    "U": "",
    "G": "  no_log_mode: redact\n  global_disable_no_log_param: true\n",
    "X": "  no_log_mode: Redact\n",
    "E": "  no_log_mode: redact\n  log_raw_request_response: true\n" + S3_PARAMS,
    "C": "  no_log_mode: redact\n",
}
# Mode E adds Gemini models, including one with a 1 s timeout for a provider read timeout.
E_MODELS = """  - model_name: gem-flash
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: os.environ/GEMINI_API_KEY}
  - model_name: gem-badkey
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: os.environ/QA_BAD_OPENAI_KEY}
  - model_name: gem-badkey-2
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: os.environ/QA_BAD_OPENAI_KEY}
  - model_name: gem-slow-1
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: os.environ/GEMINI_API_KEY, timeout: 1}
  - model_name: gem-slow-2
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: os.environ/GEMINI_API_KEY, timeout: 1}
"""
# Mode C adds a content filter that masks one word, so guardrail information lands in the spend row.
C_GUARDRAILS = """guardrails:
  - guardrail_name: cf-mask
    litellm_params:
      guardrail: litellm_content_filter
      mode: pre_call
      default_on: true
      blocked_words:
        - keyword: zephyrquartz
          action: MASK
"""


def dotenv_values(path, wanted):
    out = {}
    for line in open(path):
        k, sep, v = line.strip().partition("=")
        if sep and k in wanted:
            out[k] = v.strip().strip("'\"")
    return out


def wait_ready(p, port, name):
    for _ in range(240):
        if p.poll() is not None:
            print(f"{name}: proxy exited rc={p.returncode}")
            sys.exit(4)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health/readiness", timeout=3)
            print(f"{name}: ready on {port} pid {p.pid}")
            return
        except Exception:
            time.sleep(2)
    print(f"{name}: not ready")
    sys.exit(5)


def main():
    name, leg, mode, port, redis_port, db = sys.argv[1:7]
    workers = sys.argv[7] if len(sys.argv) > 7 else "2"
    tree = TREES[leg]
    head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", tree, "status", "--porcelain"], capture_output=True, text=True).stdout
    if head != PINS[leg] or dirty:
        print(f"INCOMPLETE tree {tree} at {head} dirty={bool(dirty)}")
        sys.exit(3)
    rundir = os.path.join(RUN, name)
    shutil.rmtree(rundir, ignore_errors=True)
    for sub in ("prom", "cb"):
        os.makedirs(os.path.join(rundir, sub))
    cfg = os.path.join(RIG, f"config-{name}.yaml")
    text = CONFIG.format(mode_lines=MODE_LINES[mode].replace("{name}", name), redis_port=redis_port,
                         callbacks=CALLBACKS[mode])
    if mode == "E":
        text = text.replace("litellm_settings:\n", E_MODELS + "litellm_settings:\n", 1)
        text += "  use_spend_logs_ledger: true\n"
    if mode == "C":
        text = text.replace("litellm_settings:\n", C_GUARDRAILS + "litellm_settings:\n", 1)
    with open(cfg, "w") as f:
        f.write(text)
    lf = dotenv_values(os.path.join(SEC, "lf.env"), ("LF_PK", "LF_SK"))
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
        "HOME": os.environ["HOME"],
        "PYTHONPATH": f"{tree}:{tree}/litellm/enterprise:{tree}/litellm/proxy-extras:{PRISMA_GEN}",
        "DATABASE_URL": f"postgresql://qa:{open(os.path.join(SEC, 'pgpw')).read().strip()}@127.0.0.1:29400/{db}",
        "LITELLM_MASTER_KEY": open(os.path.join(SEC, "mk")).read().strip(),
        "QA_BAD_OPENAI_KEY": "invalid-openai-key-for-qa",
        "LANGFUSE_PUBLIC_KEY": lf["LF_PK"],
        "LANGFUSE_SECRET_KEY": lf["LF_SK"],
        "LANGFUSE_HOST": "http://127.0.0.1:29405",
        "OTEL_EXPORTER": "otlp_http",
        "OTEL_ENDPOINT": "http://127.0.0.1:29403/v1/traces",
        "OTEL_TRACES_ENDPOINT": "http://127.0.0.1:29403/v1/traces",
        "OTEL_SERVICE_NAME": f"qa-{name}",
        "PROMETHEUS_MULTIPROC_DIR": os.path.join(rundir, "prom"),
        "QA_CB_DIR": os.path.join(rundir, "cb"),
        "QA_CB_LIGHT": os.environ.get("QA_CB_LIGHT", "0"),
        "TIMEOUT_WORKER_HEALTHCHECK": "60",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        **dotenv_values("$HOME/litellm/.env", WANTED),
    }
    if mode == "E":
        env.update(dotenv_values("$HOME/litellm/.env", ("GEMINI_API_KEY",)))
    if mode in ("E", "L"):
        env["QA_S3_KEY"] = "qa3x58679"
        env["QA_S3_SECRET"] = open(os.path.join(SEC, "s3pw")).read().strip()
    if mode != "L":
        env["LITELLM_OTEL_V2"] = "true"
    probe = subprocess.run(
        [PY, "-c", "import litellm, prisma; print(litellm.__file__, getattr(litellm, 'no_log_mode', '<absent>'), prisma.__file__)"],
        cwd=RIG, env=env, capture_output=True, text=True,
    )
    print(f"{name}: tree {tree} HEAD {head} clean; litellm.__file__ = {probe.stdout.strip()} {probe.stderr[-300:]}")
    if mode == "C":
        caddr = f"tcp://127.0.0.1:{COLLECTOR_PORTS[leg]}"
        cenv = {**env, "CONFIG_FILE_PATH": cfg, "LITELLM_JOB_ROLE": "collector", "LITELLM_COLLECTOR_ADDRESS": caddr,
                "LITELLM_LOG": "INFO", "PROMETHEUS_MULTIPROC_DIR": os.path.join(rundir, "prom-collector"),
                "QA_CB_DIR": os.path.join(rundir, "cb-collector")}
        os.makedirs(cenv["PROMETHEUS_MULTIPROC_DIR"])
        os.makedirs(cenv["QA_CB_DIR"])
        ccmd = [PY, "-m", "litellm.proxy.collector", "--address", caddr]
        print("$ " + " ".join(ccmd))
        clog = open(os.path.join(rundir, "collector.log"), "w")
        cp = subprocess.Popen(ccmd, cwd=RIG, env=cenv, stdout=clog, stderr=subprocess.STDOUT, start_new_session=True)
        open(os.path.join(rundir, "collector.pid"), "w").write(str(cp.pid))
        for _ in range(180):
            if cp.poll() is not None:
                print(f"{name}: collector exited rc={cp.returncode}")
                sys.exit(6)
            if "collector: listening" in open(os.path.join(rundir, "collector.log")).read():
                print(f"{name}: collector listening on {caddr} pid {cp.pid}")
                break
            time.sleep(2)
        else:
            print(f"{name}: collector not listening")
            sys.exit(7)
        env.update({"LITELLM_COLLECTOR_ENABLED": "true", "LITELLM_COLLECTOR_ADDRESS": caddr,
                    "LITELLM_COLLECTOR_ON_UNAVAILABLE": "drop"})
    cmd = [PY, f"{tree}/litellm/proxy/proxy_cli.py", "--config", cfg, "--port", port, "--num_workers", workers]
    print("$ " + " ".join(cmd))
    log = open(os.path.join(rundir, "proxy.log"), "w")
    p = subprocess.Popen(cmd, cwd=RIG, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    open(os.path.join(rundir, "pid"), "w").write(str(p.pid))
    wait_ready(p, port, name)


main()
