"""LLM-translation suite's `client` fixture.

The shared lifecycle (resources/scoped_key), proxy liveness gate, and e2e marker
live in the parent tests/e2e/conftest.py. PassthroughClient holds the shared
ProxyClient, so the `resources` fixture cleans up keys this suite creates. The
`sdk` fixture hands tests real provider SDK clients (OpenAI, Anthropic) pointed
at the proxy, the way customers actually call it.
"""

from collections.abc import Iterator
from typing import Final

import pytest

from lifecycle import ResourceManager
from llm_translation.cost_parity import Clients, Observation, observe, scenario_of
from llm_translation.sdk_clients import SdkClients, build_sdk_clients
from passthrough_client import PassthroughClient, build_client
from proxy_client import ProxyClient
from quota_management.spend_tracking import spend_e2e_client


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "covers: registry cell a test covers, e.g. llm.chat_completions.provider.basic.nonstream.works",
    )


@pytest.fixture(scope="session")
def client(proxy: ProxyClient) -> PassthroughClient:
    return build_client(proxy)


@pytest.fixture(scope="session")
def sdk() -> SdkClients:
    return build_sdk_clients()


@pytest.fixture(scope="session")
def spend(proxy: ProxyClient) -> spend_e2e_client.SpendClient:
    return spend_e2e_client.build_client(proxy)


@pytest.fixture(scope="module")
def observed(
    request: pytest.FixtureRequest,
    proxy: ProxyClient,
    sdk: SdkClients,
    spend: spend_e2e_client.SpendClient,
) -> Iterator[Observation]:
    """One cost parity scenario's execution, shared by its three checks: the cost
    suites parametrize this fixture indirectly at module scope, so pytest runs each
    scenario once per module and tears it down before the next one."""
    resources: Final = ResourceManager(client=proxy)
    try:
        yield observe(Clients(sdk=sdk, proxy=proxy), spend, resources, scenario_of(request))
    finally:
        resources.teardown()
