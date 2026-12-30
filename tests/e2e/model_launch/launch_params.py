"""Parametrizes a launch case over the models and routes in `launch_models.json` and registers their deployments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

import pytest
from e2e_config import unique_marker
from e2e_metadata import Capability, Domain, Mode, Route, Subject, meta
from lifecycle import ResourceManager
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute, Switch, deployment_params, provider_for
from proxy_client import ProxyClient


def _known_failure(reason: str | None) -> tuple[pytest.MarkDecorator, ...]:
    return () if reason is None else (pytest.mark.xfail(strict=True, reason=reason),)


def launches(
    route: Route,
    mode: Mode,
    only: frozenset[LaunchRoute] | None = None,
    known_failure: Callable[[str, LaunchRoute], str | None] = lambda _model, _route: None,
) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        ("model", "provider_route"),
        [
            pytest.param(
                model,
                provider_route,
                id=f"{model}-{provider_route}",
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
    known_failure: Callable[[Switch], str | None] = lambda _switch: None,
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


def register(proxy: ProxyClient, resources: ResourceManager, model: str, provider_route: LaunchRoute) -> str:
    name: Final = f"e2e-model-launch-{unique_marker()}"
    model_id: Final = proxy.create_model(name, deployment_params(model, provider_route))
    resources.defer(lambda: proxy.delete_model(model_id))
    return name


def register_switch(proxy: ProxyClient, resources: ResourceManager, switch: Switch) -> tuple[str, str]:
    return (
        register(proxy, resources, switch.writer, switch.writer_route),
        register(proxy, resources, switch.reader, switch.reader_route),
    )
