from __future__ import annotations

import warnings

import pytest
from e2e_metadata import Domain, Route, Subject, meta
from lifecycle import ResourceManager
from mcp_client import McpClient
from mcp_provider import Equal, NotCompared, Verdict
from slack_provider import compare_refusal, compare_thread

pytestmark = [pytest.mark.e2e, pytest.mark.provider_live]


def _check(verdict: Verdict) -> None:
    if isinstance(verdict, NotCompared):
        pytest.skip(f"Slack was not compared: {verdict.reason}")
    warnings.warn(f"Slack compared: {verdict}", stacklevel=2)
    assert isinstance(verdict, Equal), verdict


@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_slack_refuses_a_caller_without_a_token_the_same_way_through_the_gateway(
    client: McpClient, resources: ResourceManager
) -> None:
    _check(compare_refusal(client, resources))


@pytest.mark.mcp_hosted
@pytest.mark.covers("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds")
@meta(Subject(domain=Domain.MCP, route=Route.MCP))
def test_slack_thread_reads_the_same_through_the_gateway(client: McpClient) -> None:
    _check(compare_thread(client))
