from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from cli_harness.rate_limiter import get_default_limiter
from cli_harness.reruns import rerun_failed_assertions_once
from copilot.compat_results import pytest_runtest_makereport as pytest_runtest_makereport
from copilot.harness import CopilotHarness, copilot_harness
from copilot.setups import Deployment, ModelSetup
from e2e_config import PROXY_BASE_URL, unique_marker
from lifecycle import ResourceManager
from proxy_client import ProxyClient

COPILOT_DIR: Final = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    rerun_failed_assertions_once(config, items, COPILOT_DIR)


@dataclass(frozen=True, slots=True)
class _Client:
    proxy: ProxyClient


@pytest.fixture(scope="session")
def client(proxy: ProxyClient) -> _Client:
    return _Client(proxy)


@pytest.fixture
def setup(deployment: Deployment, proxy: ProxyClient, resources: ResourceManager) -> ModelSetup:
    model: Final = f"e2e-copilot-{unique_marker()}"
    model_id: Final = proxy.create_model(model, deployment.litellm_params, provider_live=True)
    resources.defer(lambda: proxy.delete_model(model_id))
    return ModelSetup(
        model=model,
        model_id=model_id,
        real_model_name=deployment.real_model_name,
        wire=deployment.wire,
        rate_bucket=deployment.rate_bucket,
        api_key=resources.key(models=[model], user_id=None),
    )


@pytest.fixture
def copilot(setup: ModelSetup) -> Iterator[CopilotHarness]:
    with copilot_harness(gateway=PROXY_BASE_URL, setup=setup, limiter=get_default_limiter()) as harness:
        yield harness
