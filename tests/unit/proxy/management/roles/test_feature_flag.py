from typing import Final

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute, roles_enabled
from tests.unit.proxy.management.roles.role_switch import switch_roles

OFF_VALUES: Final = (None, "", False, "false", "FALSE", "0", "yes please", "enabled", "truthy")


@pytest.mark.parametrize("value", OFF_VALUES)
def test_roles_are_off_unless_the_setting_says_true(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    switch_roles(monkeypatch, value)

    assert roles_enabled() is False


@pytest.mark.parametrize("value", (True, "true", "True"))
def test_roles_follow_the_setting_without_a_restart(monkeypatch: pytest.MonkeyPatch, value: bool | str) -> None:
    switch_roles(monkeypatch, None)
    assert roles_enabled() is False

    switch_roles(monkeypatch, value)

    assert roles_enabled() is True


def test_ui_settings_say_whether_roles_are_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    client: Final = TestClient(proxy_server.app)
    switch_roles(monkeypatch, None)
    off: Final = client.get("/get/ui_settings")
    switch_roles(monkeypatch, True)
    on: Final = client.get("/get/ui_settings")

    assert off.status_code == on.status_code == 200
    assert (off.json()["enable_custom_roles"], on.json()) == (False, {**off.json(), "enable_custom_roles": True})


def _app(includes: int) -> FastAPI:
    router: Final = APIRouter(route_class=RolesGatedRoute)

    @router.get("/v1/gated")
    async def _gated() -> dict[str, str]:
        """Do the gated thing."""
        return {"ok": "yes"}

    app: Final = FastAPI()
    if includes == 0:
        app.router.routes.extend(router.routes)
    elif includes == 1:
        app.include_router(router)
    else:
        outer: Final = APIRouter()
        outer.include_router(router)
        app.include_router(outer)
    return app


@pytest.mark.parametrize("includes", [0, 1, 2])
def test_a_gated_route_is_absent_while_roles_are_off(monkeypatch: pytest.MonkeyPatch, includes: int) -> None:
    client: Final = TestClient(_app(includes))
    switch_roles(monkeypatch, None)

    answers: Final = [client.get("/v1/gated"), client.post("/v1/gated"), client.get("/v1/gated/")]

    assert [(each.status_code, each.json()) for each in answers] == [(404, {"detail": "Not Found"})] * 3
    switch_roles(monkeypatch, True)
    assert client.get("/v1/gated").status_code == 200


@pytest.mark.parametrize("includes", [0, 1, 2])
def test_the_api_docs_say_once_that_a_gated_route_is_beta_and_needs_the_setting(includes: int) -> None:
    documented: Final = TestClient(_app(includes)).get("/openapi.json").json()["paths"]["/v1/gated"]["get"]

    assert documented["description"] == (
        "Do the gated thing.\n\nBeta: answers 404 unless `general_settings.enable_custom_roles` is true."
    )
