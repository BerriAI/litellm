"""Exercise the entire AgentCore lifecycle only in a disposable local AWS Emulator."""

import json
import time
from typing import Final

import pytest
from botocore.client import BaseClient

from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.deadline import fetch
from tests.integration.agent_discovery.emulator import emulator as emulator


def inventory() -> list[tuple[str, str | None]]:
    source: Final = Source(provider="aws_agentcore", region="us-east-1")
    cursor = None
    rows: list[tuple[str, str | None]] = []
    for _ in range(6):
        page: Final = fetch(source, cursor)
        rows.extend((agent.external_id, agent.version) for agent in page.agents)
        cursor = page.cursor
        if cursor is None:
            return sorted(rows)
    pytest.fail("Pagination did not terminate for six runtimes")


def test_agentcore_lifecycle(emulator: tuple[BaseClient, BaseClient]) -> None:
    iam, control = emulator
    assert inventory() == []
    trust: Final = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    name: Final = "shrey-a2a-demo-runtime"
    role: Final = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust))
    ids: list[str] = []
    expected: list[tuple[str, str]] = []
    try:
        image: Final = "000000000000.dkr.ecr.us-east-1.amazonaws.com/shrey-a2a-demo-test:latest"
        config: Final = {
            "agentRuntimeArtifact": {"containerConfiguration": {"containerUri": image}},
            "roleArn": role["Role"]["Arn"],
            "networkConfiguration": {"networkMode": "PUBLIC"},
        }
        for index, protocol in enumerate(("A2A", "HTTP", "MCP", "HTTP", "HTTP", "HTTP")):
            created: Final = control.create_agent_runtime(
                **config,
                agentRuntimeName=f"shrey_a2a_demo_test_{index}",
                protocolConfiguration={"serverProtocol": protocol},
                tags={"requested-prefix": "shrey-a2a-demo-"},
            )
            runtime: Final = created["agentRuntimeId"]
            ids.append(runtime)
            if protocol != "MCP":
                expected.append((runtime, created["agentRuntimeVersion"]))
        assert inventory() == sorted(expected)
        updated: Final = control.update_agent_runtime(
            **config,
            agentRuntimeId=ids[0],
            protocolConfiguration={"serverProtocol": "A2A"},
            description="updated",
        )
        assert updated["agentRuntimeVersion"] != expected[0][1]
        latest: Final = sorted([(ids[0], updated["agentRuntimeVersion"]), *expected[1:]])
        assert inventory() == latest
        assert inventory() == latest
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
