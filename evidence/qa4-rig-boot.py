"""Boot one QA proxy from a frozen tree on the Mac. Usage: boot.py <name> <leg> <mode> <port> <redis_port> <db> [workers]

leg: base = the merge base 54648499a11, head = the pinned head 5060c7f39d0, h3 = the previous head 4faab94c88a
(only to show that the shadow cases catch what 5060c7f39d0 fixes).
mode: R = no_log_mode redact + OTel v2, L = redact + legacy OTel + legacy s3 logger, U = no_log_mode unset + OTel v2,
V = redact + OTel v2 + s3_v2 (no Langfuse).
The same mode lines go to every leg; the base tree has no no_log_mode of its own.
"""

import os
import shutil
import subprocess
import sys
import time
import urllib.request

RIG = "$HOME/rigs/lit11195/stamp/qa4/rig"
S = "$SCRATCH/qa4r"
SEC = f"{S}/sec"
RUN = f"{S}/run"
PY = "$HOME/wt/lit11195/.venv/bin/python"
PRISMA_GEN = f"{S}/prismagen"
TREES = {
    "base": "$HOME/wt/lit11195-qa-b3",
    "head": "$HOME/wt/lit11195-qa-h4",
    "h3": "$HOME/wt/lit11195-qa-h3",
}
PINS = {
    "base": "54648499a115df1eb7c1a8bcd01fa24456fcf2c6",
    "head": "5060c7f39d0e34161f4aecbe58431dedfaed5543",
    "h3": "4faab94c88ab3eab7f2161e5438517c207a6a7ab",
}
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
  - model_name: resp-primary
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, silent_model: resp-shadow}}
  - model_name: resp-shadow
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}}
  - model_name: msg-primary
    litellm_params: {{model: anthropic/claude-haiku-5-5, api_key: os.environ/ANTHROPIC_API_KEY, silent_model: msg-shadow}}
  - model_name: msg-shadow
    litellm_params: {{model: anthropic/claude-haiku-5-5, api_key: os.environ/ANTHROPIC_API_KEY}}
  - model_name: msg-xprimary
    litellm_params: {{model: anthropic/claude-haiku-5-5, api_key: os.environ/ANTHROPIC_API_KEY, silent_model: xshadow-gpt}}
  - model_name: xshadow-gpt
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}}
  - model_name: resp-badshadow
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, silent_model: shadow-badkey}}
  - model_name: shadow-badkey
    litellm_params: {{model: openai/gpt-5.4-mini, api_key: os.environ/QA_BAD_OPENAI_KEY}}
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
S3_PARAMS = """  s3_callback_params:
    s3_bucket_name: qa4x58679-logs
    s3_path: {name}
    s3_region_name: us-east-1
    s3_endpoint_url: http://127.0.0.1:25206
    s3_aws_access_key_id: os.environ/QA_S3_KEY
    s3_aws_secret_access_key: os.environ/QA_S3_SECRET
"""
CALLBACKS = {
    "R": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "L": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "U": '"prometheus", "otel", "langfuse", "custom_cb.handler"',
    "V": '"prometheus", "otel", "custom_cb.handler", "s3_v2"',
}
MODE_LINES = {
    "V": "  no_log_mode: redact\n" + S3_PARAMS,
    "R": "  no_log_mode: redact\n",
    "L": "  no_log_mode: redact\n  success_callback: [\"s3\"]\n" + S3_PARAMS,
    "U": "",
}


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
    with open(cfg, "w") as f:
        f.write(text)
    lf = dotenv_values(os.path.join(SEC, "lf.env"), ("LF_PK", "LF_SK"))
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
        "HOME": os.environ["HOME"],
        "PYTHONPATH": f"{tree}:{tree}/litellm/enterprise:{tree}/litellm/proxy-extras:{PRISMA_GEN}",
        "DATABASE_URL": f"postgresql://qa:{open(os.path.join(SEC, 'pgpw')).read().strip()}@127.0.0.1:25200/{db}",
        "LITELLM_MASTER_KEY": open(os.path.join(SEC, "mk")).read().strip(),
        "QA_BAD_OPENAI_KEY": "invalid-openai-key-for-qa",
        "LANGFUSE_PUBLIC_KEY": lf["LF_PK"],
        "LANGFUSE_SECRET_KEY": lf["LF_SK"],
        "LANGFUSE_HOST": "http://127.0.0.1:25205",
        "OTEL_EXPORTER": "otlp_http",
        "OTEL_ENDPOINT": "http://127.0.0.1:25203/v1/traces",
        "OTEL_TRACES_ENDPOINT": "http://127.0.0.1:25203/v1/traces",
        "OTEL_SERVICE_NAME": f"qa4-{name}",
        "PROMETHEUS_MULTIPROC_DIR": os.path.join(rundir, "prom"),
        "QA_CB_DIR": os.path.join(rundir, "cb"),
        "QA_CB_LIGHT": os.environ.get("QA_CB_LIGHT", "0"),
        "TIMEOUT_WORKER_HEALTHCHECK": "60",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        **dotenv_values("$HOME/litellm/.env", WANTED),
    }
    if mode in ("L", "V"):
        env["QA_S3_KEY"] = "qa4x58679"
        env["QA_S3_SECRET"] = open(os.path.join(SEC, "s3pw")).read().strip()
    if mode != "L":
        env["LITELLM_OTEL_V2"] = "true"
    probe = subprocess.run(
        [PY, "-c", "import litellm, prisma; print(litellm.__file__, getattr(litellm, 'no_log_mode', '<absent>'), prisma.__file__)"],
        cwd=RIG, env=env, capture_output=True, text=True,
    )
    print(f"{name}: tree {tree} HEAD {head} clean; litellm.__file__ = {probe.stdout.strip()} {probe.stderr[-300:]}")
    cmd = [PY, f"{tree}/litellm/proxy/proxy_cli.py", "--config", cfg, "--port", port, "--num_workers", workers]
    print("$ " + " ".join(cmd))
    log = open(os.path.join(rundir, "proxy.log"), "w")
    p = subprocess.Popen(cmd, cwd=RIG, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    open(os.path.join(rundir, "pid"), "w").write(str(p.pid))
    wait_ready(p, port, name)


main()
