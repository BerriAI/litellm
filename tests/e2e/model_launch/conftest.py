from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from typing import Final

import pytest
from e2e_config import PROXY_BASE_URL, SLOW_PROVIDER_TIMEOUT_SECONDS
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import ShapeNotProduced
from model_launch.launch_models import Switch
from model_launch.launch_params import GatewayRelease, KnownFailure, KnownFailureSeen, read_gateway_release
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


@pytest.fixture(scope="session")
def gateway_release(proxy: ProxyClient) -> GatewayRelease:
    return read_gateway_release(proxy)


def _known_failure(item: pytest.Item) -> KnownFailure | None:
    marker: Final = item.get_closest_marker("known_failure")
    failure: Final = marker.args[0] if marker is not None else None
    return failure if isinstance(failure, KnownFailure) else None


@pytest.fixture(autouse=True)
def expect_known_failure(request: pytest.FixtureRequest, gateway_release: GatewayRelease) -> None:
    node: Final = request.node  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # pytest: untyped
    failure: Final = _known_failure(node) if isinstance(node, pytest.Item) else None
    if failure is None or not failure.expected_on(gateway_release):
        return
    if failure.intermittent:
        pytest.skip(failure.reason)
    request.applymarker(pytest.mark.xfail(strict=True, raises=KnownFailureSeen, reason=failure.reason))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "known_failure: the KnownFailure an open bug causes on this model launch leg")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """A launch build selects `[<model>-<route>]`, so a switch leg answers to the launch on either side of it."""
    for item in items:
        match item:
            case pytest.Function(callspec=callspec) if isinstance(switch := callspec.params.get("switch"), Switch):
                item.extra_keyword_matches.update(f"[{launch}]" for launch in switch.launch_ids)
            case _:
                pass


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None]:
    failure: Final = _known_failure(item)
    try:
        return (yield)
    except Exception as error:
        if failure is None or not item.get_closest_marker("xfail"):
            raise
        if isinstance(error, ShapeNotProduced):
            pytest.skip(f"the leg never wrote the shape its known bug needs, so it never reached the bug: {error}")
        if failure.seen_in(error):
            raise KnownFailureSeen(str(error)) from error
        raise
