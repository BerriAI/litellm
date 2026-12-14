"""Run only against a new AWS Emulator instance with its own local credentials."""

import json
import os
import shutil
import subprocess
import time
from contextlib import closing

import boto3
import pytest

from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.deadline import fetch
from tests.integration._support.process import stop_root_process


@pytest.fixture
def emulator(tmp_path, monkeypatch, unused_tcp_port):
    binary = shutil.which("aws-emulator")
    if not binary:
        pytest.skip("Install AWS Emulator to exercise the AgentCore lifecycle")

    port = str(unused_tcp_port)
    endpoint = f"https://127.0.0.1:{port}"
    state = tmp_path / ".aws" / "emulator" / port
    for key in list(os.environ):
        if key.startswith("AWS_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CA_BUNDLE", str(state / "ca.pem"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(state / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(state / "emulator_credentials"))

    process = subprocess.Popen(
        [binary, "--bind", "127.0.0.1", "-p", port, "-t", "off", "--idle-timeout", "180"],
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(150):
            assert process.poll() is None, "Emulator exited during startup"
            if (state / "emulator_credentials").is_file() and (state / "ca.pem").is_file():
                break
            time.sleep(0.2)
        else:
            pytest.fail("Emulator did not initialize")
        session = boto3.Session()
        with closing(session.client("sts", endpoint_url=endpoint)) as sts:
            assert sts.get_caller_identity()["Account"] == "000000000000"
        with (
            closing(session.client("iam", endpoint_url=endpoint)) as iam,
            closing(session.client("bedrock-agentcore-control", endpoint_url=endpoint)) as control,
        ):
            yield iam, control
    finally:
        if not stop_root_process(process):
            process.kill()
            process.wait(timeout=5)
            pytest.fail("Emulator did not stop gracefully")


def inventory():
    source = Source(provider="aws_agentcore", region="us-east-1")
    cursor = None
    rows = []
    for _ in range(6):
        page = fetch(source, cursor)
        rows.extend((agent.external_id, agent.version) for agent in page.agents)
        cursor = page.cursor
        if cursor is None:
            return sorted(rows)
    pytest.fail("Pagination did not terminate for six runtimes")


def test_agentcore_lifecycle(emulator):
    iam, control = emulator
    assert inventory() == []
    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    name = "shrey-a2a-demo-runtime"
    role = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust))
    ids = []
    expected = []
    try:
        image = "000000000000.dkr.ecr.us-east-1.amazonaws.com/shrey-a2a-demo-test:latest"
        config = {
            "agentRuntimeArtifact": {"containerConfiguration": {"containerUri": image}},
            "roleArn": role["Role"]["Arn"],
            "networkConfiguration": {"networkMode": "PUBLIC"},
        }
        for index, protocol in enumerate(("A2A", "HTTP", "MCP", "HTTP", "HTTP", "HTTP")):
            created = control.create_agent_runtime(
                **config,
                agentRuntimeName=f"shrey_a2a_demo_test_{index}",
                protocolConfiguration={"serverProtocol": protocol},
                tags={"requested-prefix": "shrey-a2a-demo-"},
            )
            runtime = created["agentRuntimeId"]
            ids.append(runtime)
            if protocol != "MCP":
                expected.append((runtime, created["agentRuntimeVersion"]))
        assert inventory() == sorted(expected)
        updated = control.update_agent_runtime(
            **config,
            agentRuntimeId=ids[0],
            protocolConfiguration={"serverProtocol": "A2A"},
            description="updated",
        )
        assert updated["agentRuntimeVersion"] != expected[0][1]
        expected[0] = (ids[0], updated["agentRuntimeVersion"])
        assert inventory() == sorted(expected)
        assert inventory() == sorted(expected)
    finally:
        for runtime in ids:
            control.delete_agent_runtime(agentRuntimeId=runtime)
        iam.delete_role(RoleName=name)
        with pytest.raises(iam.exceptions.NoSuchEntityException):
            iam.get_role(RoleName=name)
        for _ in range(100):
            if not control.list_agent_runtimes()["agentRuntimes"]:
                break
            time.sleep(0.2)
        assert control.list_agent_runtimes()["agentRuntimes"] == []
    assert inventory() == []
