from __future__ import annotations

from dataclasses import dataclass

import pytest
from e2e_config import PROXY_BASE_URL, SLOW_PROVIDER_TIMEOUT_SECONDS
from llm_translation.sdk_clients import SdkClients
from proxy_client import ProxyClient


@dataclass(frozen=True, slots=True)
class _Client:
    proxy: ProxyClient


@pytest.fixture(scope="session")
def client(proxy: ProxyClient) -> _Client:
    return _Client(proxy)


@pytest.fixture(scope="session")
def sdk() -> SdkClients:
    return SdkClients(base_url=PROXY_BASE_URL, request_timeout=SLOW_PROVIDER_TIMEOUT_SECONDS)
