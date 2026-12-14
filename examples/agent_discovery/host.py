"""Run the sandbox gateway, discovery worker and private console as separate processes."""

import json
import os
import secrets
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import quote

from catalog import PREFIX, ROLES, card


def config(arns):
    routes = []
    for key in ("stock", "freight"):
        arn = arns[key]
        url = (
            "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/"
            + quote(arn, safe="")
            + "/invocations?qualifier=DEFAULT"
        )
        routes.append(
            {
                "agent_name": PREFIX + key,
                "agent_card_params": card(key, url),
                "litellm_params": {
                    "model": "bedrock/agentcore/" + arn,
                    "custom_llm_provider": "bedrock",
                    "aws_region_name": "us-east-1",
                },
            }
        )
    return {
        "model_list": [],
        "agents": routes,
        "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY", "store_model_in_db": False},
        "litellm_settings": {"telemetry": False, "num_retries": 0},
    }


def main():
    os.umask(0o077)
    arns = json.loads(Path("runtimes.json").read_text())
    if set(arns) != set(ROLES) or len(set(arns.values())) != 4:
        raise ValueError("Expected four different runtime ARNs")
    path = Path("config.yaml").absolute()
    path.write_text(json.dumps(config(arns)))
    master, admin, viewer = [secrets.token_hex(32) for _ in range(3)]
    expiry = Path("expires").read_text().strip()
    common = dict(
        os.environ,
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        LITELLM_TELEMETRY="False",
        EXPIRES=expiry,
        AWS_DEFAULT_REGION="us-east-1",
        AWS_REGION="us-east-1",
        DISABLE_SCHEMA_UPDATE="true",
    )
    processes = []

    def start(args, **env):
        processes.append(subprocess.Popen([sys.executable, *args], env={**common, **env}))

    def server(name, port, **env):
        start(["-m", "uvicorn", name + ":app", "--port", str(port), "--host", "127.0.0.1", "--no-access-log"], **env)

    def stop(*args):
        raise SystemExit()

    signal.signal(signal.SIGTERM, stop)
    try:
        start(
            ["worker.py"],
            DISCOVERY_INSTALLATION=str(uuid.uuid5(uuid.NAMESPACE_URL, arns["stock"])),
            DISCOVERY_VIEW_TOKEN=viewer,
            DISCOVERY_ADMIN_TOKEN=admin,
            DISCOVERY_DATABASE_URL="postgresql:///shrey-demo-inventory?host=/var/run/postgresql",
        )
        server(
            "litellm.proxy.proxy_server",
            4872,
            CONFIG_FILE_PATH=str(path),
            LITELLM_MASTER_KEY=master,
            DISCOVERY_UI_SOURCE="shrey-demo-aws",
            DISCOVERY_SERVICE_URL="http://127.0.0.1:4874",
            DISCOVERY_VIEW_TOKEN=viewer,
        )
        server(
            "console", 9510, LITELLM_MASTER_KEY=master, DISCOVERY_ADMIN_TOKEN=admin, CONSOLE_NONCE=secrets.token_hex(32)
        )
        while time.time() < int(expiry):
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Demo process exited")
            time.sleep(2)
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
