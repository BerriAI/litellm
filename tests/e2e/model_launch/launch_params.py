"""Parametrizes a launch case over the models and routes in `launch_models.json` and registers their deployments."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import pytest
from e2e_config import MASTER_KEY, unique_marker
from e2e_http import NoBody, unwrap
from e2e_metadata import Capability, Domain, Mode, Route, Subject, meta, step
from lifecycle import ResourceManager
from model_launch.conversations import ShapeNotProduced
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute, Switch, deployment_params, launch_id, provider_for
from models import ReadinessDetailsResponse
from proxy_client import ProxyClient

type GatewayRelease = tuple[int, int]


@dataclass(frozen=True, slots=True)
class KnownFailure:
    """An open bug that fails a leg with `raises` carrying `says`, on gateways from `since` up to before `fixed_in`.

    Any other error still fails the leg. A leg that never wrote the shape it needs never reached the bug, so that
    failure counts as the expected one too. An `intermittent` bug fails only some runs, which no strict xfail can
    expect, so the leg is skipped wherever that bug holds."""

    reason: str
    raises: type[Exception] | tuple[type[Exception], ...]
    says: str
    fixed_in: GatewayRelease | None = None
    since: GatewayRelease | None = None
    intermittent: bool = False

    def seen_in(self, error: BaseException) -> bool:
        return isinstance(error, ShapeNotProduced) or (isinstance(error, self.raises) and self.says in str(error))

    def expected_on(self, gateway: GatewayRelease) -> bool:
        return (self.since is None or gateway >= self.since) and (self.fixed_in is None or gateway < self.fixed_in)


class KnownFailureSeen(AssertionError):
    """The leg failed with the error its open bug causes."""


def _known_failure(failure: KnownFailure | None) -> tuple[pytest.MarkDecorator, ...]:
    return () if failure is None else (pytest.mark.known_failure(failure),)


@step("Read the gateway's release from /health/readiness/details")
def read_gateway_release(proxy: ProxyClient) -> GatewayRelease:
    details: Final = unwrap(
        proxy.transport.get(
            "/health/readiness/details",
            headers=proxy.transport.bearer(MASTER_KEY),
            params=NoBody(),
            response_type=ReadinessDetailsResponse,
        )
    )
    release: Final = re.match(r"(\d+)\.(\d+)", details.litellm_version or "")
    assert release is not None, f"the gateway reports no release: {details.litellm_version!r}"
    return int(release[1]), int(release[2])


def launches(
    route: Route,
    mode: Mode,
    only: frozenset[LaunchRoute] | None = None,
    known_failure: Callable[[str, LaunchRoute], KnownFailure | None] = lambda _model, _route: None,
) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        ("model", "provider_route"),
        [
            pytest.param(
                model,
                provider_route,
                id=launch_id(model, provider_route),
                marks=(
                    *_known_failure(known_failure(model, provider_route)),
                    meta(
                        Subject(
                            domain=Domain.LLM_TRANSLATION,
                            route=route,
                            providers=(provider_for(provider_route),),
                            models=(model,),
                            capabilities=(Capability.FUNCTION_CALLING, Capability.REASONING),
                            mode=mode,
                        )
                    ),
                ),
            )
            for model, provider_route in LAUNCH_MODELS.launches(only)
        ],
    )


def switches(
    route: Route,
    mode: Mode,
    cases: Sequence[Switch] = LAUNCH_MODELS.switches(),
    known_failure: Callable[[Switch], KnownFailure | None] = lambda _switch: None,
) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        "switch",
        [
            pytest.param(
                switch,
                id=switch.id,
                marks=(
                    *_known_failure(known_failure(switch)),
                    meta(
                        Subject(
                            domain=Domain.LLM_TRANSLATION,
                            route=route,
                            providers=tuple(
                                dict.fromkeys(map(provider_for, (switch.writer_route, switch.reader_route)))
                            ),
                            models=tuple(dict.fromkeys((switch.writer, switch.reader))),
                            capabilities=(Capability.FUNCTION_CALLING, Capability.REASONING),
                            mode=mode,
                        )
                    ),
                ),
            )
            for switch in cases
        ],
    )


@step("Register {model} on {provider_route} as a new model group")
def register(proxy: ProxyClient, resources: ResourceManager, model: str, provider_route: LaunchRoute) -> str:
    name: Final = f"e2e-model-launch-{unique_marker()}"
    model_id: Final = proxy.create_model(name, deployment_params(model, provider_route))
    resources.defer(lambda: proxy.delete_model(model_id))
    return name


@step("Register {switch.writer} on {switch.writer_route} and {switch.reader} on {switch.reader_route}")
def register_switch(proxy: ProxyClient, resources: ResourceManager, switch: Switch) -> tuple[str, str]:
    return (
        register(proxy, resources, switch.writer, switch.writer_route),
        register(proxy, resources, switch.reader, switch.reader_route),
    )
