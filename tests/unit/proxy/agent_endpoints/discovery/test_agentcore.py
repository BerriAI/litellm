from collections.abc import Mapping
from typing import Final
from unittest.mock import Mock

import pytest

from litellm.proxy.agent_discovery.agentcore import list_runtimes
from litellm.proxy.agent_discovery.contracts import Agent, DiscoverySource, Page, ScopeMismatch

AWS: Final = DiscoverySource(
    provider="aws_agentcore", account="123456789012", region="us-east-1", name="Finance", credential_name="qa"
)


RUNTIME: Final = "Billing-abcdefghij"


ROW: Final = {
    "agentRuntimeId": RUNTIME,
    "agentRuntimeName": "Billing",
    "agentRuntimeVersion": "2",
    "agentRuntimeArn": AWS.runtime_prefix + RUNTIME,
}


AWS_OK: Final = {"ResponseMetadata": {"HTTPStatusCode": 200}}


class RuntimeClient:
    def __init__(self) -> None:
        self.list_agent_runtimes = Mock()
        self.get_agent_runtime = Mock()
        self.close = Mock()


@pytest.mark.parametrize("protocol", [None, "HTTP", "A2A", "AGUI", "MCP"])
def test_agentcore_checks_the_listed_version_and_retains_the_full_arn(protocol: str | None):
    client: Final = RuntimeClient()
    client.list_agent_runtimes.return_value = {**AWS_OK, "agentRuntimes": [ROW], "nextToken": "more"}
    config: Final = {"protocolConfiguration": {"serverProtocol": protocol}} if protocol else {}
    client.get_agent_runtime.return_value = {**AWS_OK, **ROW, **config}
    page, _ = list_runtimes(client, "prior", AWS)
    expected: Final = Agent(external_id=AWS.runtime_prefix + RUNTIME, name="Billing", version="2")
    assert page == Page(agents=() if protocol == "MCP" else (expected,), cursor="more")
    client.list_agent_runtimes.assert_called_once_with(maxResults=4, nextToken="prior")
    client.get_agent_runtime.assert_called_once_with(agentRuntimeId=RUNTIME, agentRuntimeVersion="2")


@pytest.mark.parametrize(
    "patch",
    [
        {"agentRuntimeArn": "wrong"},
        {"agentRuntimeVersion": "3"},
        {"agentRuntimeId": "other"},
        {"agentRuntimeName": "Payroll"},
        {"error": "partial"},
        {"protocolConfiguration": {}},
        {"protocolConfiguration": {"serverProtocol": "unknown"}},
    ],
)
def test_detail_mismatch_invalidates_the_page(patch: Mapping[str, object]):
    client: Final = RuntimeClient()
    client.list_agent_runtimes.return_value = {**AWS_OK, "agentRuntimes": [ROW]}
    client.get_agent_runtime.return_value = {**AWS_OK, **ROW, **patch}
    with pytest.raises(ValueError, match=r"runtime changed|unknown agent runtime protocol"):
        list_runtimes(client, None, AWS)


def test_invalid_runtime_name_rejected_before_detail_lookup():
    client: Final = RuntimeClient()
    client.list_agent_runtimes.return_value = {**AWS_OK, "agentRuntimes": [{**ROW, "agentRuntimeName": "   "}]}
    with pytest.raises(ValueError, match="invalid runtime row"):
        list_runtimes(client, None, AWS)
    client.get_agent_runtime.assert_not_called()


def test_wrong_region_skips_detail_lookup():
    client: Final = RuntimeClient()
    client.list_agent_runtimes.return_value = {**AWS_OK, "agentRuntimes": [{**ROW, "agentRuntimeArn": "wrong"}]}
    with pytest.raises(ScopeMismatch):
        list_runtimes(client, None, AWS)
    client.get_agent_runtime.assert_not_called()
