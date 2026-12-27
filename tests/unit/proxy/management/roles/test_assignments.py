from collections.abc import Iterator
from typing import Final

import pytest
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.permissions import BUILT_IN_ROLES
from tests.unit.proxy.management.roles.fake_database import FakeDatabase, problem

pytestmark = pytest.mark.usefixtures("row_stores")

ROLES: Final = "/management/v1/roles"


def _held_by(user_id: str) -> str:
    return f"/management/v1/users/{user_id}/roles"


ADMIN: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN, api_key="key-of-root")


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> FakeDatabase:
    monkeypatch.setenv("LITELLM_ENABLE_ROLES", "true")
    fake: Final = FakeDatabase()
    monkeypatch.setattr(proxy_server, "prisma_client", fake)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    return fake


@pytest.fixture
def caller() -> Iterator[list[UserAPIKeyAuth]]:
    who: Final = [ADMIN]
    proxy_server.app.dependency_overrides[user_api_key_auth] = lambda: who[0]
    yield who
    del proxy_server.app.dependency_overrides[user_api_key_auth]


@pytest.fixture
def client(database: FakeDatabase, caller: list[UserAPIKeyAuth]) -> TestClient:
    return TestClient(proxy_server.app)


def test_the_list_holds_the_built_in_roles_and_every_permission(client: TestClient) -> None:
    listed: Final = client.get(ROLES).json()

    assert [role["role_id"] for role in listed["roles"]] == list(BUILT_IN_ROLES)
    assert all(role["built_in"] for role in listed["roles"])
    assert "guardrail.test" in [permission["name"] for permission in listed["permissions"]]


def test_a_role_is_given_once_listed_and_taken_away(client: TestClient, database: FakeDatabase) -> None:
    given: Final = [client.put(f"{_held_by('ada')}/mcp-viewer").status_code for _ in range(2)]
    held: Final = client.get(_held_by("ada")).json()["roles"]
    taken: Final = [client.delete(f"{_held_by('ada')}/mcp-viewer").status_code for _ in range(2)]

    assert (given, taken) == ([204, 204], [204, 204])
    assert [(role["role_id"], role["name"], role["known"], role["assigned_by"]) for role in held] == [
        ("mcp-viewer", "MCP Viewer", True, "root")
    ]
    assert database.assignments == {}


def test_a_held_role_this_version_does_not_ship_has_no_name(client: TestClient, database: FakeDatabase) -> None:
    database.assignments[("ada", "from-a-newer-release")] = "root"

    held: Final = client.get(_held_by("ada")).json()["roles"]

    assert [(role["name"], role["known"]) for role in held] == [(None, False)]
    assert client.delete(f"{_held_by('ada')}/from-a-newer-release").status_code == 204
    assert database.assignments == {}


@pytest.mark.parametrize(
    "path, refusal",
    [
        (f"{_held_by('nobody')}/mcp-viewer", (404, "user-not-found")),
        (f"{_held_by('ada')}/guardrail-editor", (404, "role-not-found")),
    ],
)
def test_giving_names_what_is_missing(client: TestClient, path: str, refusal: tuple[int, str]) -> None:
    assert problem(client.put(path)) == refusal


def test_giving_needs_a_license_and_taking_away_does_not(
    client: TestClient, database: FakeDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.assignments[("ada", "mcp-viewer")] = "root"
    monkeypatch.setattr(proxy_server, "premium_user", False)

    assert problem(client.put(f"{_held_by('ada')}/mcp-admin")) == (403, "enterprise-license-required")
    assert client.delete(f"{_held_by('ada')}/mcp-viewer").status_code == 204
    assert database.assignments == {}


NEW_ROLE: Final = {"name": "x", "permissions": ["guardrail.test"]}
CALLS: Final = (
    ("GET", ROLES, None),
    ("GET", _held_by("ada"), None),
    ("PUT", f"{_held_by('ada')}/mcp-viewer", None),
    ("DELETE", f"{_held_by('ada')}/mcp-viewer", None),
    ("POST", ROLES, NEW_ROLE),
    ("PUT", f"{ROLES}/r", {**NEW_ROLE, "version": 1}),
    ("DELETE", f"{ROLES}/r", None),
)


@pytest.mark.parametrize(
    "who",
    [
        UserAPIKeyAuth(user_id="ada", user_role=LitellmUserRoles.INTERNAL_USER),
        UserAPIKeyAuth(user_id="ada", user_role=LitellmUserRoles.ORG_ADMIN),
        UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
        UserAPIKeyAuth(user_id="ada", user_role=LitellmUserRoles.PROXY_ADMIN, api_key="cached-before-a-demotion"),
        UserAPIKeyAuth(user_id="gone", user_role=LitellmUserRoles.PROXY_ADMIN, api_key="cached-before-a-deletion"),
        UserAPIKeyAuth(user_id="ada", user_role=LitellmUserRoles.PROXY_ADMIN, jwt_claims={"scope": "openid"}),
        UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="key-without-a-user"),
    ],
    ids=["internal", "org_admin", "view_only", "demoted", "deleted", "jwt_without_the_scope", "no_user"],
)
@pytest.mark.parametrize("method, path, body", CALLS)
def test_only_someone_who_is_a_proxy_admin_now_manages_roles(
    client: TestClient,
    database: FakeDatabase,
    caller: list[UserAPIKeyAuth],
    who: UserAPIKeyAuth,
    method: str,
    path: str,
    body: dict[str, object] | None,
) -> None:
    caller[0] = who

    assert problem(client.request(method, path, json=body)) == (403, "forbidden")
    assert database.assignments == {}


def _proxy_admin(**sign_in: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth.model_validate({"user_role": LitellmUserRoles.PROXY_ADMIN, **sign_in})


def _marked(flag: str) -> UserAPIKeyAuth:
    token: Final = _proxy_admin(user_id="ada", api_key="token-of-ada")
    setattr(token, flag, True)
    return token


@pytest.mark.parametrize(
    "who",
    [
        _proxy_admin(api_key="litellm_proxy_master_key"),
        _proxy_admin(user_id="ada", jwt_claims={"scope": "openid litellm_proxy_admin"}),
        _proxy_admin(user_id="ada", jwt_claims={"scope": ["litellm_proxy_admin"]}),
        _marked("authenticated_by_custom_auth"),
        _proxy_admin(user_id="default_user_id", api_key="ui-session"),
    ],
    ids=["master_key", "jwt_scope", "jwt_scope_list", "custom_auth", "built_in_admin_without_a_row"],
)
def test_a_sign_in_that_makes_an_admin_now_manages_roles(
    client: TestClient, database: FakeDatabase, caller: list[UserAPIKeyAuth], who: UserAPIKeyAuth
) -> None:
    caller[0] = who

    assert client.put(f"{_held_by('ada')}/mcp-viewer").status_code == 204
    assert list(database.assignments) == [("ada", "mcp-viewer")]


@pytest.mark.parametrize("method, path, body", CALLS)
def test_a_database_failure_is_a_503_and_is_logged(
    client: TestClient,
    database: FakeDatabase,
    caller: list[UserAPIKeyAuth],
    caplog: pytest.LogCaptureFixture,
    method: str,
    path: str,
    body: dict[str, object] | None,
) -> None:
    caller[0] = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="litellm_proxy_master_key")
    database.failure = ConnectionError("away")

    assert problem(client.request(method, path, json=body)) == (503, "roles-unavailable")
    assert "Could not reach the stored roles" in caplog.text


@pytest.mark.parametrize("method, path, body", CALLS)
def test_no_database_is_a_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: dict[str, object] | None
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    assert problem(client.request(method, path, json=body)) == (503, "roles-unavailable")


@pytest.mark.parametrize("method, path, body", CALLS)
def test_the_routes_do_not_exist_while_roles_are_off(
    client: TestClient,
    database: FakeDatabase,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: dict[str, object] | None,
) -> None:
    monkeypatch.delenv("LITELLM_ENABLE_ROLES")

    response: Final = client.request(method, path, json=body)

    assert (response.status_code, response.json(), database.assignments) == (404, {"detail": "Not Found"}, {})


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", _held_by("a%00b")),
        ("PUT", f"{_held_by('a%00b')}/mcp-viewer"),
        ("DELETE", f"{_held_by('ada')}/a%00b"),
        ("DELETE", f"{ROLES}/a%00b"),
    ],
)
def test_an_id_no_database_can_hold_is_refused_as_bad_input(client: TestClient, method: str, path: str) -> None:
    assert client.request(method, path).status_code == 400
