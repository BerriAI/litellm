from collections.abc import Iterator
from typing import Final

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.change_request_routes import router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

_PATH: Final = "/v1/change_requests"
_NOT_JSON: Final = {"detail": {"code": "invalid_body", "message": "Send a JSON object.", "field": "body"}}
_FORM: Final = "application/x-www-form-urlencoded"
_BODY: Final = {"resource_type": "agent", "team_id": "team", "change": {}}


def _auth_error(code: int, param: str) -> ProxyException:
    return ProxyException(message="from auth", type="invalid_request_error", param=param, code=code)


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Iterator[FastAPI]:
    monkeypatch.setenv("LITELLM_ENABLE_AGENT_CHANGE_REQUESTS", "true")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    built: Final = FastAPI()
    built.include_router(router)

    async def auth(request: Request) -> UserAPIKeyAuth:
        # Real authentication parses a form body before the route runs.
        if request.headers.get("content-type") == _FORM:
            await request.form()
        return UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)

    built.dependency_overrides[user_api_key_auth] = auth
    yield built


@pytest.mark.parametrize("content_type", [_FORM, "multipart/form-data; boundary=x"])
def test_a_form_body_is_refused_as_not_json(app: FastAPI, content_type: str) -> None:
    answer: Final = TestClient(app).post(_PATH, content=b"a=1", headers={"Content-Type": content_type})
    assert (answer.status_code, answer.json()) == (400, _NOT_JSON)


def test_a_form_body_without_a_key_is_answered_by_authentication(app: FastAPI) -> None:
    def fail() -> UserAPIKeyAuth:
        raise _auth_error(401, "api_key")

    app.dependency_overrides[user_api_key_auth] = fail
    with pytest.raises(ProxyException) as raised:
        TestClient(app).post(_PATH, content=b"a=1", headers={"Content-Type": _FORM})
    assert (raised.value.code, raised.value.param) == ("401", "api_key")


def test_a_body_that_authentication_cannot_parse_is_refused_the_same_way(app: FastAPI) -> None:
    def fail() -> UserAPIKeyAuth:
        raise _auth_error(400, "request_body")

    app.dependency_overrides[user_api_key_auth] = fail
    answer: Final = TestClient(app).post(_PATH, content=b"{")
    assert (answer.status_code, answer.json()) == (400, _NOT_JSON)


@pytest.mark.parametrize(("code", "param"), [(401, "request_body"), (400, "model")])
def test_every_other_answer_of_authentication_is_left_alone(app: FastAPI, code: int, param: str) -> None:
    def fail() -> UserAPIKeyAuth:
        raise _auth_error(code, param)

    app.dependency_overrides[user_api_key_auth] = fail
    with pytest.raises(ProxyException) as raised:
        TestClient(app).post(_PATH, json=_BODY)
    assert (raised.value.code, raised.value.param) == (str(code), param)


def test_without_a_database_the_store_is_unavailable(app: FastAPI) -> None:
    answer: Final = TestClient(app).post(_PATH, json=_BODY)
    assert (answer.status_code, answer.json()) == (
        503,
        {"detail": {"code": "store_unavailable", "message": "Change requests require a database."}},
    )


def test_a_member_without_the_agent_features_is_refused(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"disable_agents_for_internal_users": True})
    assert TestClient(app).post(_PATH, json=_BODY).status_code == 403


@pytest.mark.parametrize("value", ["false", "unreadable", None])
@pytest.mark.parametrize("content", [b"{", b"{}"])
def test_the_route_does_not_exist_while_off(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, value: str | None, content: bytes
) -> None:
    if value is None:
        monkeypatch.delenv("LITELLM_ENABLE_AGENT_CHANGE_REQUESTS")
    else:
        monkeypatch.setenv("LITELLM_ENABLE_AGENT_CHANGE_REQUESTS", value)
    client: Final = TestClient(app)
    answer: Final = client.post(_PATH, content=content)
    unknown: Final = client.post("/v1/unheard_of", content=content)
    assert (
        (answer.status_code, answer.json()) == (unknown.status_code, unknown.json()) == (404, {"detail": "Not Found"})
    )


def test_the_route_is_in_no_api_schema_while_on(app: FastAPI) -> None:
    assert _PATH not in app.openapi()["paths"]
