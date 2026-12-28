from typing import Final

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.permissions import Permission
from tests.unit.proxy.management.roles.fake_database import FakeDatabase, problem
from tests.unit.proxy.management.roles.role_switch import switch_roles

pytestmark = pytest.mark.usefixtures("row_stores")

ROLES: Final = "/management/v1/roles"
NAMES: Final = sorted(permission.value for permission in Permission)
ANY_NAME: Final = st.sampled_from([*NAMES, "from.a.newer.release", "another.new.one"])


ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="litellm_proxy_master_key")


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> FakeDatabase:
    switch_roles(monkeypatch, True)
    fake: Final = FakeDatabase()
    monkeypatch.setattr(proxy_server, "prisma_client", fake)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: ADMIN)
    return fake


@pytest.fixture
def client(store: FakeDatabase) -> TestClient:
    return TestClient(proxy_server.app)


def _create(client: TestClient, name: str = "Tuner", *permissions: str) -> dict[str, object]:
    created: Final = client.post(ROLES, json={"name": name, "permissions": list(permissions or ("guardrail.test",))})
    assert created.status_code == 201, created.text
    return created.json()


def test_a_role_is_created_listed_changed_and_deleted(client: TestClient, store: FakeDatabase) -> None:
    role: Final = _create(client, "  Tuner  ", "guardrail.read", "guardrail.test")
    path: Final = f"{ROLES}/{role['role_id']}"
    listed: Final = client.get(ROLES).json()["roles"]
    changed: Final = client.put(path, json={"name": "Reader", "permissions": ["guardrail.read"], "version": 1}).json()

    assert (role["name"], role["version"]) == ("Tuner", 1)
    assert listed == [role]
    assert (changed["name"], changed["permissions"], changed["version"]) == ("Reader", ["guardrail.read"], 2)
    assert (client.delete(path).status_code, store.roles) == (204, {})


def test_each_refusal(client: TestClient, store: FakeDatabase) -> None:
    role: Final = _create(client)
    _create(client, "Other")
    path: Final = f"{ROLES}/{role['role_id']}"
    update: Final = {"name": "Tuner", "permissions": ["guardrail.test"], "version": 1}
    new: Final = {"name": "Tuner", "permissions": NAMES[:1]}
    store.assignments[("ada", str(role["role_id"]))] = "root"

    assert problem(client.post(ROLES, json=new)) == (409, "role-name-taken")
    assert problem(client.put(path, json={**update, "name": "Other"})) == (409, "role-name-taken")
    assert problem(client.put(path, json={**update, "version": 9})) == (409, "role-changed")
    assert problem(client.put(f"{ROLES}/nothing", json=update)) == (404, "role-not-found")
    assert problem(client.delete(path)) == (409, "role-in-use")
    assert problem(client.delete(f"{ROLES}/nothing")) == (404, "role-not-found")
    assert sorted(str(row["name"]) for row in store.roles.values()) == ["Other", "Tuner"]


@pytest.mark.parametrize(
    "body",
    [
        {"name": " ", "permissions": ["guardrail.test"]},
        {"name": "x" * 101, "permissions": ["guardrail.test"]},
        {"name": "x", "permissions": []},
        {"name": "x", "permissions": ["from.a.newer.release"]},
        {"name": "x", "permissions": ["guardrail.test", "from.a.newer.release"]},
        {"name": "x", "permissions": ["guardrail.test"], "built_in": True},
        {"name": "a\x00b", "permissions": ["guardrail.test"]},
        {"name": "x", "description": "a\x00b", "permissions": ["guardrail.test"]},
    ],
)
def test_a_malformed_role_is_not_stored(client: TestClient, store: FakeDatabase, body: dict[str, object]) -> None:
    assert client.post(ROLES, json=body).status_code in {400, 422}
    assert store.roles == {}


def test_only_adding_power_needs_a_license(
    client: TestClient, store: FakeDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    role: Final = _create(client, "Tuner", "guardrail.read", "guardrail.test")
    path: Final = f"{ROLES}/{role['role_id']}"
    monkeypatch.setattr(proxy_server, "premium_user", False)

    created: Final = client.post(ROLES, json={"name": "New", "permissions": NAMES[:1]})
    grown: Final = client.put(path, json={"name": "Tuner", "permissions": NAMES[:1], "version": 1})
    shrunk: Final = client.put(path, json={"name": "Tuner", "permissions": ["guardrail.read"], "version": 1})

    assert problem(created) == problem(grown) == (403, "enterprise-license-required")
    assert (shrunk.status_code, client.delete(path).status_code) == (200, 204)


def _store(store: FakeDatabase, stored: frozenset[str]) -> None:
    store.roles.clear()
    store.roles["r"] = {"role_id": "r", "name": "R", "description": "", "permissions": sorted(stored), "version": 1}


def _update_stored(client: TestClient, store: FakeDatabase, stored: frozenset[str], sent: frozenset[str]) -> object:
    _store(store, stored)
    return client.put(f"{ROLES}/r", json={"name": "R", "permissions": sorted(sent), "version": 1})


STORED: Final = st.frozensets(ANY_NAME, min_size=1)
FUZZ: Final = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


@given(stored=STORED, sent=st.frozensets(ANY_NAME))
@FUZZ
def test_an_unknown_name_is_refused_even_when_it_is_stored(
    client: TestClient, store: FakeDatabase, stored: frozenset[str], sent: frozenset[str]
) -> None:
    newer: Final = "from.a.newer.release"

    response: Final = _update_stored(client, store, stored | {newer}, sent | {newer})

    assert response.status_code in {400, 422}
    assert store.roles["r"]["permissions"] == sorted(stored | {newer})


@given(stored=STORED, sent=st.frozensets(st.sampled_from(NAMES), min_size=1))
@FUZZ
def test_a_save_stores_exactly_what_was_sent(
    client: TestClient, store: FakeDatabase, stored: frozenset[str], sent: frozenset[str]
) -> None:
    response: Final = _update_stored(client, store, stored, sent)

    assert response.status_code == 200
    assert store.roles["r"]["permissions"] == sorted(sent)
    assert response.json()["permissions"] == sorted(sent)


def test_a_stored_name_this_version_does_not_know_is_not_listed(client: TestClient, store: FakeDatabase) -> None:
    _store(store, frozenset({"guardrail.test", "from.a.newer.release"}))

    response: Final = client.get(ROLES)

    assert response.status_code == 200
    assert [role["permissions"] for role in response.json()["roles"]] == [["guardrail.test"]]
