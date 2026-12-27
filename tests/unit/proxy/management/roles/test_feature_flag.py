from typing import Final

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute, roles_enabled
from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UISettingsResponse

OFF_VALUES: Final = (None, "", "false", "FALSE", "0", "1", "yes", "on", "enabled", "truthy")


def _set_flag(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("LITELLM_ENABLE_ROLES", raising=False)
    else:
        monkeypatch.setenv("LITELLM_ENABLE_ROLES", value)


@pytest.mark.parametrize("value", OFF_VALUES)
def test_roles_are_off_unless_the_variable_says_true(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    _set_flag(monkeypatch, value)

    assert roles_enabled() is False


@pytest.mark.parametrize("value", ("true", "TRUE", " True "))
def test_roles_follow_the_variable_without_a_restart(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    _set_flag(monkeypatch, None)
    assert roles_enabled() is False

    _set_flag(monkeypatch, value)

    assert roles_enabled() is True


@pytest.mark.parametrize("off_value", OFF_VALUES)
def test_ui_settings_mention_roles_only_while_they_are_on(
    monkeypatch: pytest.MonkeyPatch, off_value: str | None
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    client: Final = TestClient(proxy_server.app)
    _set_flag(monkeypatch, off_value)
    off: Final = client.get("/get/ui_settings")
    _set_flag(monkeypatch, "true")
    on: Final = client.get("/get/ui_settings")

    assert off.status_code == on.status_code == 200
    assert list(off.json()) == [
        "values",
        "field_schema",
        "source",
        "enable_change_requests",
        "supports_similarity_threshold",
        "ui_theme_image_uploads_available",
    ]
    assert on.json() == {**off.json(), "enable_roles": True}


def _app(includes: int) -> FastAPI:
    router: Final = APIRouter(route_class=RolesGatedRoute)

    @router.get("/v1/gated", include_in_schema=True)
    async def _gated() -> dict[str, str]:
        return {"ok": "yes"}

    app: Final = FastAPI()

    @app.get("/v1/open")
    async def _open() -> dict[str, str]:
        return {"ok": "yes"}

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
    _set_flag(monkeypatch, None)

    answers: Final = [client.get("/v1/gated"), client.post("/v1/gated"), client.get("/v1/gated/")]

    assert [(each.status_code, each.json()) for each in answers] == [(404, {"detail": "Not Found"})] * 3
    _set_flag(monkeypatch, "true")
    assert client.get("/v1/gated").status_code == 200


@pytest.mark.parametrize("includes", [0, 1, 2])
def test_no_api_docs_or_type_generator_lists_a_gated_route(monkeypatch: pytest.MonkeyPatch, includes: int) -> None:
    _set_flag(monkeypatch, "true")
    app: Final = _app(includes)
    for route in app.routes:
        if isinstance(route, APIRoute):
            route.include_in_schema = True

    assert list(TestClient(app).get("/openapi.json").json()["paths"]) == ["/v1/open"]


@pytest.mark.asyncio
async def test_the_route_list_leaves_out_a_gated_route(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_flag(monkeypatch, "true")

    async def _gated() -> dict[str, str]:
        return {"ok": "yes"}

    before: Final = await proxy_server.get_routes()
    gated: Final = RolesGatedRoute("/v1/gated", _gated)
    monkeypatch.setattr(proxy_server.app.router, "routes", [*proxy_server.app.router.routes, gated])

    assert await proxy_server.get_routes() == before


def test_the_ui_settings_schema_does_not_name_roles() -> None:
    assert "enable_roles" not in str(UISettingsResponse.model_json_schema(mode="serialization"))
