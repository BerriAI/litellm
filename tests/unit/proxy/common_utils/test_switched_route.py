import os
from collections.abc import Callable
from typing import Final

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from typing_extensions import override

from litellm.proxy import proxy_server
from litellm.proxy.agent_discovery.api import DiscoveryRoute
from litellm.proxy.agent_endpoints.change_request_route import ChangeRequestGatedRoute
from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.proxy.control_plane.proxy.allowlist import DataplaneRoute, mounted_dataplane_routes, route_table
from litellm.proxy.guardrails.anthropic_inference_hooks.endpoints import InferenceHooksRoute
from litellm.proxy.guardrails.anthropic_inference_hooks.settings import INFERENCE_HOOKS_REGISTRY
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import SafeRouteAdder
from litellm.types.proxy.guardrails.anthropic_inference_hooks import AnthropicInferenceHooksSettings
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests
from tests.unit.proxy.agent_endpoints.discovery_switch import switch_discovery
from tests.unit.proxy.management.roles.role_switch import switch_roles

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


def _switch_inference_hooks(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    settings: Final = AnthropicInferenceHooksSettings(signing_secret="whsec_c3ludGhldGljLWtleS0x") if on else None
    monkeypatch.setattr(INFERENCE_HOOKS_REGISTRY, "_settings", settings)


_SWITCHED: Final = (
    (_ThirdFeatureRoute, _env_switch(_THIRD_SWITCH)),
    (InferenceHooksRoute, _switch_inference_hooks),
    (ChangeRequestGatedRoute, switch_change_requests),
    (RolesGatedRoute, switch_roles),
    (DiscoveryRoute, switch_discovery),
)
_UNLISTED: Final = tuple((route, turn) for route, turn in _SWITCHED if not route.listed)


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
def test_a_route_that_is_off_answers_404_itself_to_a_caller_that_wants_only_the_route(
    monkeypatch: pytest.MonkeyPatch, route_class: type[APIRoute], turn: Callable[[pytest.MonkeyPatch, bool], None]
) -> None:
    turn(monkeypatch, False)
    app: Final = _app(route_class)
    assert SafeRouteAdder.add_api_route_if_not_exists(app, _PATH, _target, ["POST"])
    own_route_only: Final = {"X-LiteLLM-Own-Route-Only": "true"}

    # A control plane sends this, since the switch can turn off after it read it on.
    refused: Final = TestClient(app).post(_PATH, headers=own_route_only)
    assert (refused.status_code, refused.json()) == (404, {"detail": "Not Found"})
    assert TestClient(app).post(_PATH).json() == "target"
    turn(monkeypatch, True)
    assert TestClient(app).post(_PATH, headers=own_route_only).json() == "hidden"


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
async def test_the_proxy_lists_a_released_route_and_the_control_plane_leaves_out_one_whose_switch_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch, route_class: type[SwitchedRoute], listed: bool
) -> None:
    route: Final = route_class(_PATH, _hidden, methods=["POST"])
    monkeypatch.setattr(proxy_server.app.router, "routes", [*proxy_server.app.router.routes, route])

    served: Final = await proxy_server.get_routes()

    assert (_PATH in {entry["path"] for entry in served["routes"]}) is listed
    # While it is off its path goes to a pass-through, which the control plane must not reach.
    assert route not in mounted_dataplane_routes()


class _ReportedRoute(_ThirdFeatureRoute):
    ui_setting = "third_feature"


def test_the_control_plane_carries_a_switched_route_with_the_setting_that_reports_its_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route: Final = _ReportedRoute(
        _PATH, _hidden, methods=["POST"], openapi_extra=route_category(RouteCategory.MANAGEMENT)
    )
    monkeypatch.setattr(proxy_server.app.router, "routes", [*proxy_server.app.router.routes, route])

    assert DataplaneRoute(_PATH, ("POST",), RouteCategory.MANAGEMENT, "third_feature") in route_table(
        mounted_dataplane_routes()
    )
