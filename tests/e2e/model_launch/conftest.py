from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pytest
from e2e_config import PROXY_BASE_URL, REQUEST_TIMEOUT
from guardrails.guardrails_client import GuardrailsClient
from llm_translation.sdk_clients import SdkClients
from proxy_client import ProxyClient

# A high-effort turn can wait over a minute for its next byte: Claude Sonnet 5.6 on azure_ai timed out at the suite's
# 60 second default on four case legs of Buildkite builds 4224 and 4231 (2026-12-30)
HIGH_EFFORT_TURN_TIMEOUT: Final = 300.0


@dataclass(frozen=True, slots=True)
class _Client:
    proxy: ProxyClient


@pytest.fixture(scope="session")
def client(proxy: ProxyClient) -> _Client:
    return _Client(proxy)


@pytest.fixture(scope="session")
def sdk() -> SdkClients:
    return SdkClients(base_url=PROXY_BASE_URL, request_timeout=max(REQUEST_TIMEOUT, HIGH_EFFORT_TURN_TIMEOUT))


@pytest.fixture(scope="session")
def guardrails(proxy: ProxyClient) -> GuardrailsClient:
    return GuardrailsClient(proxy)
