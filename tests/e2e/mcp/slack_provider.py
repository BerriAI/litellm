"""The real Slack MCP server, asked directly and through the gateway."""

from __future__ import annotations

import json
from functools import partial
from typing import Final

import pytest
from e2e_config import PROXY_BASE_URL, unique_marker
from e2e_metadata import step
from hosted_read import hosted_connection, required
from lifecycle import ResourceManager
from mcp_client import McpClient
from mcp_native_read import Connection, ToolRequest
from mcp_provider import (
    SLACK_URL,
    Answer,
    Ask,
    Provider,
    ProviderSetupError,
    Verdict,
    compare,
    read_directly,
    read_through,
    refused_directly,
    refused_through,
)


@step("Register Slack with no credential and compare its refusal directly and through the gateway")
def compare_refusal(client: McpClient, resources: ResourceManager) -> Verdict:
    alias: Final = "slack" + unique_marker().replace("-", "")
    server_id: Final = client.register_server(
        server_name=alias, alias=alias, url=SLACK_URL, auth_type="true_passthrough"
    )
    resources.defer(lambda: client.delete_server(server_id))
    _ = client.await_registered(server_id)
    key: Final = client.generate_key(user_id=f"e2e-{alias}", mcp_servers=[server_id])
    resources.defer(lambda: client.proxy.delete_key(key))
    return _verdict(
        partial(refused_directly, SLACK_URL), partial(refused_through, Connection(PROXY_BASE_URL, alias, key))
    )


@step("Compare one Slack thread read directly and through the gateway")
def compare_thread(client: McpClient) -> Verdict:
    """`TOKEN` must belong to the Slack user whose credential the gateway holds for the connection."""
    thread: Final = ToolRequest(
        "slack_read_thread",
        {
            "channel_id": required("Slack", "CHANNEL_ID"),
            "message_ts": required("Slack", "THREAD_TS"),
            "response_format": "detailed",
        },
    )
    slack: Final = Provider("Slack", SLACK_URL, thread, required("Slack", "TOKEN"))
    marker: Final = required("Slack", "REPLY_MARKER")
    with hosted_connection(client, "Slack") as connection:
        return _verdict(partial(_seeded_thread, slack, marker), partial(read_through, connection, thread))


def _seeded_thread(slack: Provider, marker: str) -> Answer:
    answer: Final = read_directly(slack)
    if json.dumps(marker)[1:-1] not in json.dumps(answer["result"]):
        raise ProviderSetupError("the thread does not hold the seeded reply")
    return answer


def _verdict(ask_direct: Ask, ask_gateway: Ask) -> Verdict:
    """A setup failure's traceback would print the Slack token among the arguments, so only its message is kept."""
    try:
        return compare(ask_direct, ask_gateway)
    except ProviderSetupError as failure:
        raise pytest.fail.Exception(f"Slack setup: {failure}", pytrace=False) from None
