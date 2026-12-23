"""A route behind a switch is listed, for API docs and for a control plane, once its feature says so."""

from typing import Final

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from typing_extensions import override

from litellm.proxy import proxy_server
from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.proxy.control_plane.proxy.allowlist import mounted_dataplane_routes

_PATH: Final = "/v1/behind_a_switch"


class _UnreleasedRoute(SwitchedRoute):
    @property
    @override
    def switched_off(self) -> bool:
        return True


class _ReleasedRoute(_UnreleasedRoute):
    listed = True


_CASES: Final = ((_UnreleasedRoute, False), (_ReleasedRoute, True))


async def _answer() -> str:
    return "on"


@pytest.mark.parametrize(("route_class", "listed"), _CASES)
def test_the_api_docs_list_a_released_route_that_is_off(route_class: type[SwitchedRoute], listed: bool) -> None:
    router: Final = APIRouter(route_class=route_class)
    router.add_api_route(_PATH, _answer, methods=["POST"], include_in_schema=not listed)
    app: Final = FastAPI()
    app.include_router(router)

    assert (_PATH in app.openapi()["paths"]) is listed
    assert TestClient(app).post(_PATH).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(("route_class", "listed"), _CASES)
async def test_the_proxy_and_the_control_plane_list_a_released_route(
    monkeypatch: pytest.MonkeyPatch, route_class: type[SwitchedRoute], listed: bool
) -> None:
    route: Final = route_class(_PATH, _answer, methods=["POST"])
    monkeypatch.setattr(proxy_server.app.router, "routes", [*proxy_server.app.router.routes, route])

    served: Final = await proxy_server.get_routes()

    assert (_PATH in {entry["path"] for entry in served["routes"]}) is listed
    assert (route in mounted_dataplane_routes()) is listed
