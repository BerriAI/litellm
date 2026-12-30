from __future__ import annotations

from dataclasses import dataclass

import pytest
from guardrails.guardrails_client import GuardrailsClient
from llm_translation.sdk_clients import SdkClients, build_sdk_clients
from proxy_client import ProxyClient


@dataclass(frozen=True, slots=True)
class _Client:
    proxy: ProxyClient


@pytest.fixture(scope="session")
def client(proxy: ProxyClient) -> _Client:
    return _Client(proxy)


@pytest.fixture(scope="session")
def sdk() -> SdkClients:
    return build_sdk_clients()


@pytest.fixture(scope="session")
def guardrails(proxy: ProxyClient) -> GuardrailsClient:
    return GuardrailsClient(proxy)
