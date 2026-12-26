from __future__ import annotations

import uuid
from functools import partial
from queue import Queue
from typing import Final

import pytest
from e2e import mcp_provider
from e2e.mcp_native_read import Connection
from e2e.mcp_provider import Equal, ProviderSource
from integration._support import mcp_provider_fakes as fakes
from integration._support.client import Gateway, Scenario
from integration._support.mcp import McpPeer, register_mcp


def _connection(scenario: Scenario, url: str, **fields: object) -> Connection:
    alias: Final = "provider" + uuid.uuid4().hex[:8]
    server: Final = register_mcp(scenario, McpPeer(url, Queue()), alias, **fields)
    key: Final = scenario.key(object_permission={"mcp_servers": [server]})
    return Connection(str(scenario.gateway.client.base_url), alias, key)


@pytest.mark.parametrize(
    "source", (fakes.MICROSOFT_LEARN, fakes.AWS_KNOWLEDGE, fakes.DEEPWIKI), ids=lambda source: source.name
)
def test_a_provider_answers_the_same_through_the_gateway(gateway: Gateway, source: ProviderSource) -> None:
    with source.open() as provider, gateway.scenario() as scenario:
        connection: Final = _connection(scenario, provider.url, static_headers={**provider.headers})
        verdict: Final = mcp_provider.compare(
            partial(mcp_provider.read_directly, provider),
            partial(mcp_provider.read_through, connection, provider.question),
        )
        assert verdict == Equal()


def test_a_refusal_for_want_of_a_token_reaches_the_caller_with_the_providers_sign_in_document(gateway: Gateway) -> None:
    with fakes.slack_without_a_token() as url, gateway.scenario() as scenario:
        connection: Final = _connection(scenario, url, auth_type="true_passthrough")
        verdict: Final = mcp_provider.compare(
            partial(mcp_provider.refused_directly, url), partial(mcp_provider.refused_through, connection)
        )
        assert verdict == Equal()
