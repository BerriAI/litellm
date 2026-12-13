from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager
from functools import partial
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from litellm.proxy import _lazy_features, proxy_server
from litellm.proxy._types import LiteLLMRoutes, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests import routes
from litellm.proxy.change_requests.routes import router
from litellm.proxy.change_requests.types import Refusal
from tests.unit.proxy.test_component_allowlists import (
    _backend_lifespan,  # pyright: ignore[reportPrivateUsage]  # component test setup restores the shared proxy lifespan
    _gateway_lifespan,  # pyright: ignore[reportPrivateUsage]  # same setup for the gateway
)

APP: Final = FastAPI()
APP.include_router(router)
APP.exception_handlers.update(proxy_server.app.exception_handlers)
CLIENT: Final = TestClient(APP)
ROUTES: Final = (
    ("GET", "/v1/change_requests"),
    ("POST", "/v1/change_requests"),
    ("GET", "/v1/change_requests/p-1"),
    ("POST", "/v1/change_requests/p-1/withdraw"),
    ("POST", "/v1/change_requests/p-1/decide"),
    ("POST", "/v1/change_requests/rollback"),
)


OFF_REQUESTS: Final = (
    *ROUTES,
    ("DELETE", "/v1/change_requests"),
    ("PUT", "/v1/change_requests/p-1"),
)


@pytest.mark.parametrize(
    ("component_lifespan", "enabled_status"),
    ((None, 401), (_backend_lifespan, 401), (_gateway_lifespan, 404)),
    ids=("proxy", "backend", "gateway"),
)
@pytest.mark.parametrize("eager", (False, True), ids=("lazy", "eager"))
def test_change_requests_are_only_served_on_management_components(
    monkeypatch: pytest.MonkeyPatch,
    component_lifespan: Callable[..., AbstractAsyncContextManager[Mapping[str, object]]] | None,
    enabled_status: int,
    eager: bool,
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", str(eager).lower())
    monkeypatch.setattr(proxy_server, "master_key", "unit-test-master")
    application: Final = FastAPI()
    application.exception_handlers.update(proxy_server.app.exception_handlers)
    features: Final = tuple(
        feature for feature in _lazy_features.LAZY_FEATURES if feature.matches("/v1/change_requests")
    )
    _lazy_features.attach_lazy_features(application, features)
    if component_lifespan is not None:
        application.router.lifespan_context = partial(component_lifespan, lifespan=application.router.lifespan_context)

    with TestClient(application) as client:
        missing: Final = client.get("/v1/missing")
        for enabled in (True, False, True):
            monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": enabled})
            for method, path in ROUTES:
                response = client.request(method, path)
                assert response.status_code == (enabled_status if enabled else 404), response.text
                if response.status_code == 404:
                    assert response.content == missing.content


@pytest.mark.parametrize("settings", [{}, {"enable_change_requests": False}, {"enable_change_requests": "false"}])
@pytest.mark.parametrize(("method", "path"), OFF_REQUESTS)
def test_with_the_switch_off_every_request_answers_like_a_route_that_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, settings: Mapping[str, object], method: str, path: str
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    monkeypatch.setattr(proxy_server, "master_key", "unit-test-master")
    response: Final = CLIENT.request(method, path, content=b"{not json", headers={"Content-Type": "application/json"})
    unknown: Final = CLIENT.request(method, "/v1/no_such_route")
    assert (response.status_code, response.json()) == (unknown.status_code, unknown.json())
    assert response.status_code == 404


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_with_the_switch_on_every_route_needs_a_key(monkeypatch: pytest.MonkeyPatch, method: str, path: str) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": True})
    monkeypatch.setattr(proxy_server, "master_key", "unit-test-master")
    assert CLIENT.request(method, path).status_code == 401


@pytest.mark.parametrize(
    ("value", "status"),
    [("on", 401), ("YES", 401), ("1", 401), ("off", 404), ("invalid", 404), (" on ", 404)],
)
def test_quoted_switch_values_control_whether_the_list_needs_a_key(
    monkeypatch: pytest.MonkeyPatch, value: str, status: int
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": value})
    monkeypatch.setattr(proxy_server, "master_key", "unit-test-master")
    assert CLIENT.get("/v1/change_requests").status_code == status


def test_the_switch_stored_in_the_database_turns_the_routes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    settings: Final = proxy_server.ProxyConfig().settings
    settings.apply_db_row("general_settings", {"enable_change_requests": True})
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    monkeypatch.setattr(proxy_server, "master_key", "unit-test-master")
    assert CLIENT.get("/v1/change_requests").status_code == 401


@pytest.fixture
def signed_in(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": "true"})
    assert callable(user_api_key_auth)
    APP.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="ana", team_id="team-a", user_role=LitellmUserRoles.INTERNAL_USER
    )
    yield
    APP.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/v1/change_requests?status=merged", None),
        ("POST", "/v1/change_requests/p-1/decide", {"deploy": False, "reason": "x"}),
        ("POST", "/v1/change_requests/p-1/decide", {"note": "x"}),
        ("POST", "/v1/change_requests", {"resource_type": "skill"}),
        ("POST", "/v1/change_requests/rollback", {"resource_type": "agent", "resource_id": "a-1", "version": "latest"}),
        ("POST", "/v1/change_requests/rollback", {"resource_type": "agent", "resource_id": "a-1"}),
    ],
    ids=(
        "unknown-status",
        "unknown-decide-field",
        "decide-without-deploy",
        "unknown-resource-type",
        "rollback-to-a-named-version",
        "rollback-without-a-version",
    ),
)
@pytest.mark.usefixtures("signed_in")
def test_a_request_the_routes_do_not_accept_is_refused_with_422(
    method: str, path: str, body: Mapping[str, object] | None
) -> None:
    assert CLIENT.request(method, path, json=body).status_code == 422


@pytest.mark.usefixtures("signed_in")
def test_withdraw_reports_a_body_validation_error_for_an_unknown_field() -> None:
    response: Final = CLIENT.post("/v1/change_requests/p-1/withdraw", json={"note": "test"})
    assert response.status_code == 422
    assert response.json() == {
        "detail": [{"type": "value_error", "loc": ["body"], "msg": "Omit the body or send an empty JSON object"}]
    }


@pytest.mark.usefixtures("signed_in")
def test_listing_needs_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    response: Final = CLIENT.get("/v1/change_requests")
    assert (response.status_code, response.json()) == (500, {"detail": "Prisma client not initialized"})


def test_a_refusal_is_raised_with_its_status_and_detail_and_a_result_is_returned() -> None:
    with pytest.raises(HTTPException) as refused:
        routes._answer(Refusal(status_code=409, detail="Change request p-1 is already decided"))  # pyright: ignore[reportPrivateUsage]  # isolate response mapping from database access
    assert (refused.value.status_code, refused.value.detail) == (409, "Change request p-1 is already decided")
    result: Final = object()
    assert routes._answer(result) is result  # pyright: ignore[reportPrivateUsage]  # successful responses pass through the same helper


@pytest.mark.usefixtures("signed_in")
def test_an_internal_user_blocked_from_agents_is_blocked_from_change_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_change_requests": True, "disable_agents_for_internal_users": True}
    )
    assert CLIENT.get("/v1/change_requests").status_code == 403


OPERATIONS: Final = {
    "/v1/change_requests": {"get", "post"},
    "/v1/change_requests/rollback": {"post"},
    "/v1/change_requests/{proposal_id}": {"get"},
    "/v1/change_requests/{proposal_id}/withdraw": {"post"},
    "/v1/change_requests/{proposal_id}/decide": {"post"},
}


def _change_request_operations(schema: Mapping[str, object]) -> Mapping[str, frozenset[str]]:
    paths: Final = TypeAdapter(dict[str, dict[str, object]]).validate_python(schema["paths"])
    return {path: frozenset(item) for path, item in paths.items() if path.startswith("/v1/change_requests")}


def test_every_route_is_in_the_openapi_schema() -> None:
    assert _change_request_operations(APP.openapi()) == OPERATIONS


def test_withdraw_documents_the_optional_empty_object() -> None:
    path: Final = "/v1/change_requests/{proposal_id}/withdraw"
    assert APP.openapi()["paths"][path]["post"]["requestBody"] == {
        "required": False,
        "content": {"application/json": {"schema": {"type": "object", "maxProperties": 0}}},
    }


def test_a_proxy_that_has_not_loaded_the_routes_still_lists_them_in_its_openapi_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "app", FastAPI())
    stubbed: Final = proxy_server.get_openapi_schema()
    assert _change_request_operations(stubbed) == OPERATIONS


@pytest.mark.parametrize("loaded", [False, True])
def test_filtered_docs_omit_change_requests_before_and_after_loading(
    monkeypatch: pytest.MonkeyPatch, loaded: bool
) -> None:
    app: Final = FastAPI()
    if loaded:
        app.include_router(router)
        app.state.lazy_loaded = {routes.__name__}
    monkeypatch.setattr(proxy_server, "app", app)
    schema: Final = proxy_server.custom_openapi()
    assert all(path not in schema["paths"] for path in OPERATIONS)
    assert not {"Proposal", "ProposeRequest", "DecideRequest", "RollbackRequest"} & set(schema["components"]["schemas"])


def test_every_route_is_listed_for_route_checks() -> None:
    served: Final = {route.path for route in router.routes if isinstance(route, APIRoute)}
    assert served == set(LiteLLMRoutes.change_request_routes.value)
    assert served <= set(LiteLLMRoutes.self_managed_routes.value)
    assert served <= set(LiteLLMRoutes.management_routes.value)


@pytest.mark.parametrize(
    ("settings", "approve"),
    [
        ({}, False),
        ({"change_request_approvers": ["proxy_admin"]}, False),
        ({"change_request_approvers": ["proxy_admin", "team_admin"]}, True),
        ({"change_request_approvers": "team_admin"}, False),
    ],
)
def test_team_admins_approve_only_when_the_setting_lists_them(
    monkeypatch: pytest.MonkeyPatch, settings: Mapping[str, object], approve: bool
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    assert routes.team_admins_approve() is approve


def test_team_admins_approve_when_the_setting_is_stored_in_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    settings: Final = proxy_server.ProxyConfig().settings
    settings.apply_db_row("general_settings", {"change_request_approvers": ["proxy_admin", "team_admin"]})
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    assert routes.team_admins_approve() is True
