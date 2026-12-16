from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from cli_harness.rate_limiter import get_default_limiter
from cli_harness.reruns import rerun_failed_assertions_once
from e2e_config import PROXY_BASE_URL, unique_marker
from lifecycle import ResourceManager
from models import KeyGenerateBody, ModelInfoBody, ModelNewBody, TeamNewBody
from proxy_client import ProxyClient

from antigravity.compat_results import pytest_runtest_makereport as pytest_runtest_makereport
from antigravity.harness import AntigravityHarness, antigravity_harness
from antigravity.setups import Deployment, ModelSetup

ANTIGRAVITY_DIR: Final = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    rerun_failed_assertions_once(config, items, ANTIGRAVITY_DIR)


@dataclass(frozen=True, slots=True)
class _Client:
    proxy: ProxyClient


@pytest.fixture(scope="session")
def client(proxy: ProxyClient) -> _Client:
    return _Client(proxy)


@pytest.fixture
def setup(deployment: Deployment, proxy: ProxyClient, resources: ResourceManager) -> ModelSetup:
    model: Final = deployment.model_name
    team_id: Final = proxy.create_team(TeamNewBody(team_alias=f"e2e-antigravity-{unique_marker()}", models=[model]))
    resources.defer(lambda: proxy.delete_team(team_id))
    api_key: Final = proxy.generate_key(KeyGenerateBody(team_id=team_id, models=[model]))
    resources.defer(lambda: proxy.delete_key(api_key))
    model_id: Final = proxy.register_model(
        ModelNewBody(
            model_name=model, litellm_params=deployment.litellm_params, model_info=ModelInfoBody(team_id=team_id)
        ),
        listed_for=api_key,
        provider_live=True,
    )
    resources.defer(lambda: proxy.delete_model(model_id))
    return ModelSetup(model=model, model_id=model_id, rate_bucket=deployment.rate_bucket, api_key=api_key)


@pytest.fixture
def antigravity(setup: ModelSetup) -> Iterator[AntigravityHarness]:
    with antigravity_harness(
        gateway=PROXY_BASE_URL, api_key=setup.api_key, rate_bucket=setup.rate_bucket, limiter=get_default_limiter()
    ) as harness:
        yield harness
