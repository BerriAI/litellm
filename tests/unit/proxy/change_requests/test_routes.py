from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._lazy_features import inject_lazy_stubs
from litellm.proxy._types import LiteLLMRoutes, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests import routes
from litellm.proxy.change_requests.routes import router
from litellm.proxy.change_requests.types import Refusal

APP: Final = FastAPI()
APP.include_router(router)
APP.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)
CLIENT: Final = TestClient(APP)
ROUTES: Final = (
    ("GET", "/v1/change_requests"),
    ("POST", "/v1/change_requests"),
    ("GET", "/v1/change_requests/p-1"),
    ("POST", "/v1/change_requests/p-1/withdraw"),
    ("POST", "/v1/change_requests/p-1/decide"),
)


OFF_REQUESTS: Final = (
    *ROUTES,
    ("DELETE", "/v1/change_requests"),
    ("PUT", "/v1/change_requests/p-1"),
)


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


def test_the_switch_stored_in_the_database_turns_the_routes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    settings: Final = proxy_server.ProxyConfig().settings
    settings.apply_db_row("general_settings", {"enable_change_requests": True})
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    monkeypatch.setattr(proxy_server, "master_key", "unit-test-master")
    assert CLIENT.get("/v1/change_requests").status_code == 401


@pytest.fixture
def signed_in(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": "true"})
    APP.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="ana", team_id="team-a", user_role=LitellmUserRoles.INTERNAL_USER
    )
    yield
    APP.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/v1/change_requests?status=merged", None),
        ("POST", "/v1/change_requests/p-1/decide", {"deploy": True}),
        ("POST", "/v1/change_requests/p-1/decide", {"deploy": False, "reason": "x"}),
        ("POST", "/v1/change_requests", {"resource_type": "skill"}),
    ],
    ids=("unknown-status", "deploy-not-yet-served", "unknown-decide-field", "unknown-resource-type"),
)
@pytest.mark.usefixtures("signed_in")
def test_a_request_the_routes_do_not_accept_is_refused_with_422(
    method: str, path: str, body: Mapping[str, object] | None
) -> None:
    assert CLIENT.request(method, path, json=body).status_code == 422


@pytest.mark.usefixtures("signed_in")
def test_listing_needs_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    response: Final = CLIENT.get("/v1/change_requests")
    assert (response.status_code, response.json()) == (500, {"detail": "Prisma client not initialized"})


def test_a_refusal_is_raised_with_its_status_and_detail_and_a_result_is_returned() -> None:
    with pytest.raises(HTTPException) as refused:
        routes._answer(Refusal(status_code=409, detail="Change request p-1 is already decided"))
    assert (refused.value.status_code, refused.value.detail) == (409, "Change request p-1 is already decided")
    result: Final = object()
    assert routes._answer(result) is result


@pytest.mark.usefixtures("signed_in")
def test_an_internal_user_blocked_from_agents_is_blocked_from_change_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "disable_agents_for_internal_users", True)
    assert CLIENT.get("/v1/change_requests").status_code == 403


def test_the_routes_stay_out_of_the_openapi_schema() -> None:
    assert not [path for path in APP.openapi()["paths"] if path.startswith("/v1/change_requests")]
    stubbed: Final = inject_lazy_stubs({"paths": {}}, frozenset())["paths"]
    assert not [path for path in stubbed if path.startswith("/v1/change_requests")]


def test_every_route_is_listed_for_route_checks() -> None:
    served: Final = {route.path for route in router.routes}
    assert served == set(LiteLLMRoutes.change_request_routes.value)
    assert served <= set(LiteLLMRoutes.self_managed_routes.value)
    assert served <= set(LiteLLMRoutes.management_routes.value)
