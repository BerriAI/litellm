import os
from typing import Final

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from typing_extensions import override

from litellm.proxy import proxy_server
from litellm.proxy.agent_endpoints.change_request_route import ChangeRequestGatedRoute
from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.proxy.control_plane.proxy.allowlist import mounted_dataplane_routes
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import SafeRouteAdder

_PATH: Final = "/v1/behind_a_switch"
_THIRD_SWITCH: Final = "A_THIRD_FEATURE"


class _ThirdFeatureRoute(SwitchedRoute):
    """A feature that does nothing but subclass: nothing else in the proxy names it."""

    @property
    @override
    def switched_off(self) -> bool:
        return os.getenv(_THIRD_SWITCH) != "true"


_SWITCHED: Final = (
    (_ThirdFeatureRoute, _THIRD_SWITCH),
    (ChangeRequestGatedRoute, "LITELLM_ENABLE_AGENT_CHANGE_REQUESTS"),
    (RolesGatedRoute, "LITELLM_ENABLE_ROLES"),
)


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


@pytest.mark.parametrize(("route_class", "switch"), _SWITCHED)
def test_a_pass_through_takes_the_path_of_a_route_that_is_off(
    monkeypatch: pytest.MonkeyPatch, route_class: type[APIRoute], switch: str
) -> None:
    monkeypatch.delenv(switch, raising=False)
    app: Final = _app(route_class)
    assert TestClient(app).post(_PATH).status_code == 404
    assert SafeRouteAdder.add_api_route_if_not_exists(app, _PATH, _target, ["POST"])
    assert TestClient(app).post(_PATH).json() == "target"
    # The hidden route was there first, so it takes its path back when the switch is turned on.
    monkeypatch.setenv(switch, "true")
    assert TestClient(app).post(_PATH).json() == "hidden"


@pytest.mark.parametrize(("route_class", "switch"), _SWITCHED)
def test_no_pass_through_takes_the_path_of_a_route_that_is_on(
    monkeypatch: pytest.MonkeyPatch, route_class: type[APIRoute], switch: str
) -> None:
    monkeypatch.setenv(switch, "true")
    app: Final = _app(route_class)
    assert not SafeRouteAdder.add_api_route_if_not_exists(app, _PATH, _target, ["POST"])
    assert TestClient(app).post(_PATH).json() == "hidden"


@pytest.mark.parametrize(("route_class", "switch"), _SWITCHED)
def test_no_api_schema_lists_a_switched_route(
    monkeypatch: pytest.MonkeyPatch, route_class: type[APIRoute], switch: str
) -> None:
    monkeypatch.setenv(switch, "true")
    app: Final = _app(route_class)
    for route in app.routes:
        if isinstance(route, SwitchedRoute):
            route.include_in_schema = True
    assert _PATH not in app.openapi()["paths"]


class _ReleasedRoute(_ThirdFeatureRoute):
    listed = True


_LISTING: Final = ((_ThirdFeatureRoute, False), (_ReleasedRoute, True))


@pytest.mark.parametrize(("route_class", "listed"), _LISTING)
def test_the_api_docs_list_a_released_route_that_is_off(route_class: type[SwitchedRoute], listed: bool) -> None:
    app: Final = _app(route_class)

    assert (_PATH in app.openapi()["paths"]) is listed
    assert TestClient(app).post(_PATH).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(("route_class", "listed"), _LISTING)
async def test_the_proxy_and_the_control_plane_list_a_released_route(
    monkeypatch: pytest.MonkeyPatch, route_class: type[SwitchedRoute], listed: bool
) -> None:
    route: Final = route_class(_PATH, _hidden, methods=["POST"])
    monkeypatch.setattr(proxy_server.app.router, "routes", [*proxy_server.app.router.routes, route])

    served: Final = await proxy_server.get_routes()

    assert (_PATH in {entry["path"] for entry in served["routes"]}) is listed
    assert (route in mounted_dataplane_routes()) is listed
