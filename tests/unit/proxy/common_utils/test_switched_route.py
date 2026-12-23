import os
from collections.abc import Callable
from typing import Final

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from typing_extensions import override

from litellm.proxy.agent_endpoints.change_request_route import ChangeRequestGatedRoute
from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import SafeRouteAdder
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests

_PATH: Final = "/v1/behind_a_switch"
_THIRD_SWITCH: Final = "A_THIRD_FEATURE"


class _ThirdFeatureRoute(SwitchedRoute):
    """A feature that does nothing but subclass: nothing else in the proxy names it."""

    @property
    @override
    def switched_off(self) -> bool:
        return os.getenv(_THIRD_SWITCH) != "true"


def _env_switch(variable: str) -> Callable[[pytest.MonkeyPatch, bool], None]:
    def turn(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
        monkeypatch.setenv(variable, "true" if on else "false")

    return turn


_SWITCHED: Final = (
    (_ThirdFeatureRoute, _env_switch(_THIRD_SWITCH)),
    (ChangeRequestGatedRoute, switch_change_requests),
    (RolesGatedRoute, _env_switch("LITELLM_ENABLE_ROLES")),
)
_UNLISTED: Final = tuple(pair for pair in _SWITCHED if pair[0] is not ChangeRequestGatedRoute)


def _hidden() -> str:
    return "hidden"


def _target() -> str:
    return "target"


def _app(route_class: type[APIRoute]) -> FastAPI:
    router: Final = APIRouter(route_class=route_class)
    router.add_api_route(_PATH, _hidden, methods=["POST"])
    app: Final = FastAPI()
    app.include_router(router)
    return app


@pytest.mark.parametrize(("route_class", "turn"), _SWITCHED)
def test_a_pass_through_takes_the_path_of_a_route_that_is_off(
    monkeypatch: pytest.MonkeyPatch, route_class: type[APIRoute], turn: Callable[[pytest.MonkeyPatch, bool], None]
) -> None:
    turn(monkeypatch, False)
    app: Final = _app(route_class)
    assert TestClient(app).post(_PATH).status_code == 404
    assert SafeRouteAdder.add_api_route_if_not_exists(app, _PATH, _target, ["POST"])
    assert TestClient(app).post(_PATH).json() == "target"
    # The hidden route was there first, so it takes its path back when the switch is turned on.
    turn(monkeypatch, True)
    assert TestClient(app).post(_PATH).json() == "hidden"


@pytest.mark.parametrize(("route_class", "turn"), _SWITCHED)
def test_no_pass_through_takes_the_path_of_a_route_that_is_on(
    monkeypatch: pytest.MonkeyPatch, route_class: type[APIRoute], turn: Callable[[pytest.MonkeyPatch, bool], None]
) -> None:
    turn(monkeypatch, True)
    app: Final = _app(route_class)
    assert not SafeRouteAdder.add_api_route_if_not_exists(app, _PATH, _target, ["POST"])
    assert TestClient(app).post(_PATH).json() == "hidden"


@pytest.mark.parametrize(("route_class", "turn"), _UNLISTED)
def test_no_api_schema_lists_an_unreleased_route(
    monkeypatch: pytest.MonkeyPatch, route_class: type[APIRoute], turn: Callable[[pytest.MonkeyPatch, bool], None]
) -> None:
    turn(monkeypatch, True)
    app: Final = _app(route_class)
    for route in app.routes:
        if isinstance(route, SwitchedRoute):
            route.include_in_schema = True
    assert _PATH not in app.openapi()["paths"]
