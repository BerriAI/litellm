import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from opensandbox.resolver_auth import VerifyError
from pydantic import ValidationError

from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.credential_endpoints import exchange, scoped, targets
from litellm.proxy.credential_endpoints.exchange import Destination, Exchange, Outbound, check_destination, router
from litellm.proxy.credential_endpoints.targets import Target, registered_targets, resolver_endpoint
from litellm.repositories.scoped_credentials_repository import ScopedCredentialsRepository

_ORDERS: Final = Target(id="orders", host="staging.example.com", path="/orders/{id}")
_SAVED: Final = "saved-value-" + "a" * 8
_MISSING: Final = "00000000-0000-0000-0000-000000000009"
_BOB: Final = {"x-user": "bob"}
_CAROL: Final = {"x-user": "carol"}
_ADMIN: Final = {"x-user": "alice", "x-role": LitellmUserRoles.PROXY_ADMIN.value}


def _listed(value: object) -> list[object]:
    assert isinstance(value, list)
    return value


class Postgres:
    """In-memory database client for route tests."""

    def __init__(self) -> None:
        self.rows: Final[dict[object, dict[str, object]]] = {}
        self.grants: Final[dict[tuple[object, object], dict[str, object]]] = {}

    def owned(self, credential: object, user: object, managed: object) -> bool:
        row: Final = self.rows.get(credential)
        return row is not None and (row["user_id"] == user or row["team_id"] in _listed(managed))

    @asynccontextmanager
    async def tx(self, *, timeout: timedelta) -> AsyncIterator["Postgres"]:
        yield self

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        if "pg_advisory_xact_lock" in query:
            return []
        if "AS grantee" in query:
            held: Final = self.grants.get((args[0], args[1]))
            row: Final = self.rows.get(args[1])
            return [{**row, "grantee": held["user_id"], "resource": held["resource"]}] if held and row else []
        user, teams, session = args
        mine: Final = [row for row in self.rows.values() if row["user_id"] == user or row["team_id"] in _listed(teams)]
        return [row for row in mine if row["session_id"] in (None, session)]

    async def execute_raw(self, query: str, *args: object) -> int:
        statement: Final = " ".join(query.split())
        if statement.startswith('INSERT INTO "LiteLLM_CredentialsTable"'):
            credential, name, target, policy, encrypted, user, team, session = args
            owner: Final = {"user_id": user if team is None else None, "team_id": team, "session_id": session}
            row: Final = {"id": credential, "name": name, "target": target, "policy": policy, "encrypted": encrypted}
            self.rows[credential] = {**row, **owner, "expires": "2030-01-01" if session else None}
            return 1
        if statement.startswith('UPDATE "LiteLLM_CredentialsTable" SET credential_values'):
            if self.owned(*args[:3]):
                self.rows[args[0]]["encrypted"] = args[3]
            return int(self.owned(*args[:3]))
        if statement.startswith('DELETE FROM "LiteLLM_CredentialsTable" WHERE credential_id'):
            return int(self.owned(*args) and bool(self.rows.pop(args[0])))
        sandbox, user, credentials, resources = args
        for key in [key for key, held in self.grants.items() if (key[0], held["user_id"]) == (sandbox, user)]:
            del self.grants[key]
        for credential, resource in zip(_listed(credentials), _listed(resources), strict=True):
            if credential in self.rows and (sandbox, credential) not in self.grants:
                self.grants[(sandbox, credential)] = {"user_id": user, "resource": resource or None}
        return 1


class Sandboxes:
    """Stands in for OpenSandbox's caller check. A test token is the id of the sandbox it was issued to."""

    @staticmethod
    def verify_caller(credential: str, *, document_subject: str) -> str:
        if not credential:
            raise VerifyError("missing_credential")
        return credential


class Gateway:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.teams: Final[dict[str, list[str]]] = {"alice": ["red"], "bob": ["red"], "carol": []}
        self.database: Final = Postgres()
        app: Final = FastAPI()
        app.include_router(router)
        store: Final = ScopedCredentialsRepository(self.database)
        app.dependency_overrides.update({user_api_key_auth: self.signed_in, scoped.repository: lambda: store})
        monkeypatch.setattr(scoped, "load_active_user_by_id", self.user)
        monkeypatch.setattr(exchange, "verifier", lambda endpoint, jwks: Sandboxes())
        self.http: Final = TestClient(app)

    @staticmethod
    def signed_in(request: Request) -> UserAPIKeyAuth:
        role: Final = request.headers.get("x-role", LitellmUserRoles.INTERNAL_USER.value)
        return UserAPIKeyAuth(user_id=request.headers["x-user"], user_role=LitellmUserRoles(role))

    async def user(self, user_id: str) -> LiteLLM_UserTable | str:
        if user_id == "outage":
            return "unavailable"
        return (
            LiteLLM_UserTable(user_id=user_id, teams=self.teams[user_id]) if user_id in self.teams else "no_active_key"
        )

    def save(self, headers: Mapping[str, str], **fields: str) -> str:
        body: Final = {"name": "Orders", "target": "orders", "value": _SAVED, **fields}
        response: Final = self.http.post("/credentials/scoped", json=body, headers=headers)
        assert response.status_code == 200, response.text
        return response.json()["id"]

    def listed(self, headers: Mapping[str, str], query: str = "") -> list[tuple[str, bool]]:
        body: Final = self.http.get(f"/credentials/scoped{query}", headers=headers).json()
        return [(item["id"], item["manage"]) for item in body["credentials"]]

    def grant(
        self,
        headers: Mapping[str, str],
        sandbox: str,
        *credentials: str,
        session: str | None = None,
        resource: str = "42",
    ) -> list[object]:
        wanted: Final = [{"id": credential, "resource": resource} for credential in credentials]
        body: Final = {"session_id": session, "credentials": wanted}
        response: Final = self.http.put(f"/credentials/scoped/sandboxes/{sandbox}", json=body, headers=headers)
        assert response.status_code == 200, response.text
        return response.json()["rules"]

    def resolve(
        self, sandbox: str, credential: str, path: str = "/orders/42", sent: Mapping[str, str] | None = None,
        token: str | None = None,
    ) -> tuple[int, object]:  # fmt: skip
        request: Final = _exchange(path).request.model_copy(update={"headers": sent or {}})
        update: Final = {"subject": sandbox, "credential": f"cred-{credential}", "request": request}
        body: Final = {**_exchange().model_copy(update=update).model_dump(), "binding": "orders"}
        caller: Final = {"OpenSandbox-Egress-Credential": sandbox if token is None else token}
        response: Final = self.http.post("/resolve", json=body, headers=caller)
        return response.status_code, response.json().get("headers")


def _exchange(path: str = "/orders/42") -> Exchange:
    return Exchange(
        subject="sandbox",
        credential=f"cred-{_MISSING}",
        destination=Destination(scheme="https", authority="staging.example.com:443", sni="staging.example.com"),
        request=Outbound(method="GET", host="staging.example.com", path=path, headers={}),
    )


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> Iterator[Gateway]:
    monkeypatch.setenv("LITELLM_SALT_KEY", "unit-test-salt")
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([_ORDERS.model_dump()]))
    monkeypatch.setenv("LITELLM_CREDENTIAL_JWKS", "https://sandbox.example.com/v1/credential-vault")
    monkeypatch.setenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", "https://gateway.example.com")
    yield Gateway(monkeypatch)


def test_granted_sandbox_gets_the_saved_header_for_the_approved_request_only(gateway: Gateway) -> None:
    saved: Final = gateway.save(_BOB)
    rules: Final = gateway.grant(_BOB, "box", saved, _MISSING)
    assert rules == [{"id": saved, "host": "staging.example.com", "method": "GET", "path": "/orders/42"}]
    header: Final = {"Authorization": f"Bearer {_SAVED}"}
    assert gateway.resolve("box", saved) == (200, header)
    assert gateway.resolve("box", saved, sent={"Authorization": "Bearer moyai-placeholder"}) == (200, header)
    assert gateway.resolve("box", saved, "/orders/43") == (403, None)
    assert gateway.resolve("another-box", saved) == (403, None)
    assert gateway.resolve("box", saved, token="another-box") == (403, None)
    assert gateway.resolve("box", saved, token="") == (401, None)
    assert gateway.grant(_BOB, "box") == []
    assert gateway.resolve("box", saved) == (403, None)


def test_resolve_is_absent_until_the_sandbox_key_service_is_configured(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: Final = gateway.save(_BOB)
    gateway.grant(_BOB, "box", saved)
    caller: Final = {"OpenSandbox-Egress-Credential": "box"}
    assert gateway.http.post("/resolve", content="{}", headers=caller).status_code == 400
    monkeypatch.delenv("LITELLM_CREDENTIAL_JWKS")
    assert gateway.resolve("box", saved) == (404, None)
    assert gateway.http.get("/credentials/scoped", headers=_BOB).json()["resolver"] is None


def test_team_credential_is_used_by_teammates_and_managed_only_by_its_admin(gateway: Gateway) -> None:
    shared: Final = gateway.save(_ADMIN, team_id="red")
    assert gateway.listed(_BOB) == [(shared, False)]
    assert gateway.listed(_ADMIN) == [(shared, True)]
    assert gateway.listed(_CAROL) == []
    assert gateway.http.delete(f"/credentials/scoped/{shared}", headers=_BOB).status_code == 404
    assert gateway.grant(_CAROL, "box", shared) == []
    gateway.grant(_BOB, "box", shared)
    gateway.grant(_ADMIN, "box", shared)
    gateway.grant(_ADMIN, "box")
    assert gateway.resolve("box", shared)[0] == 200
    assert gateway.http.delete(f"/credentials/scoped/{shared}", headers=_ADMIN).status_code == 200
    assert gateway.resolve("box", shared) == (403, None)
    assert gateway.listed(_BOB) == []


def test_sandboxes_share_a_credential_with_independent_resources_and_revocation(gateway: Gateway) -> None:
    shared: Final = gateway.save(_ADMIN, team_id="red")
    gateway.grant(_BOB, "first", shared, resource="42")
    gateway.grant(_ADMIN, "second", shared, resource="43")
    assert gateway.resolve("first", shared, "/orders/42")[0] == 200
    assert gateway.resolve("first", shared, "/orders/43") == (403, None)
    assert gateway.resolve("second", shared, "/orders/42") == (403, None)
    gateway.grant(_BOB, "first")
    assert gateway.resolve("first", shared) == (403, None)
    assert gateway.resolve("second", shared, "/orders/43")[0] == 200


@pytest.mark.parametrize(
    ("headers", "fields"),
    [(_BOB, {"team_id": "red"}), (_ADMIN, {"team_id": "blue"}), (_ADMIN, {"team_id": "red", "session_id": "s1"})],
)
def test_team_credential_needs_an_admin_on_that_team_and_is_never_session_only(
    gateway: Gateway, headers: Mapping[str, str], fields: Mapping[str, str]
) -> None:
    body: Final = {"name": "Orders", "target": "orders", "value": _SAVED, **fields}
    assert gateway.http.post("/credentials/scoped", json=body, headers=headers).status_code == 403
    assert gateway.http.post("/credentials/scoped", json={**body, "team_id": ""}, headers=headers).status_code == 422
    assert gateway.database.rows == {}


def test_session_credential_is_offered_and_granted_only_in_its_session(gateway: Gateway) -> None:
    temporary: Final = gateway.save(_BOB, session_id="s1")
    assert gateway.listed(_BOB, "?session_id=s1") == [(temporary, True)]
    assert gateway.listed(_BOB, "?session_id=s2") == []
    assert gateway.listed(_BOB) == []
    assert gateway.grant(_BOB, "box", temporary, session="s2") == []
    assert gateway.resolve("box", temporary) == (403, None)
    assert len(gateway.grant(_BOB, "box", temporary, session="s1")) == 1
    assert gateway.resolve("box", temporary)[0] == 200


def test_resolve_stops_once_the_grantee_leaves_the_team(gateway: Gateway) -> None:
    shared: Final = gateway.save(_ADMIN, team_id="red")
    gateway.grant(_BOB, "box", shared)
    assert gateway.resolve("box", shared)[0] == 200
    gateway.teams["bob"] = []
    assert gateway.resolve("box", shared) == (403, None)


def test_redefining_a_target_retires_the_credentials_saved_for_it(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: Final = gateway.save(_BOB)
    gateway.grant(_BOB, "box", saved)
    redefined: Final = _ORDERS.model_copy(update={"header": "X-API-Key"})
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([redefined.model_dump()]))
    assert gateway.resolve("box", saved) == (403, None)
    assert gateway.listed(_BOB) == []


def test_only_the_owner_rotates_and_the_sandbox_gets_the_new_value(gateway: Gateway) -> None:
    saved: Final = gateway.save(_BOB)
    gateway.grant(_BOB, "box", saved)
    rotated: Final = "rotated-value"
    path: Final = f"/credentials/scoped/{saved}"
    assert gateway.http.patch(path, json={"value": rotated}, headers=_CAROL).status_code == 404
    assert gateway.http.patch(path, json={"value": "two\nlines"}, headers=_BOB).status_code == 400
    assert gateway.http.patch(path, json={"value": rotated}, headers=_BOB).status_code == 200
    assert gateway.resolve("box", saved) == (200, {"Authorization": f"Bearer {rotated}"})


def test_user_without_a_gateway_account_is_refused(gateway: Gateway) -> None:
    assert gateway.http.get("/credentials/scoped", headers={"x-user": "stranger"}).status_code == 403
    assert gateway.http.get("/credentials/scoped", headers={"x-user": "outage"}).status_code == 503
    forged: Final = "/credentials/scoped/sandboxes/Box%0Aforged"
    assert gateway.http.put(forged, json={"credentials": []}, headers=_BOB).status_code == 422


@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY])
@pytest.mark.parametrize(
    ("method", "route", "allowed"),
    [
        ("GET", "/credentials/scoped", True),
        ("POST", "/credentials/scoped", True),
        ("PATCH", f"/credentials/scoped/{_MISSING}", True),
        ("DELETE", f"/credentials/scoped/{_MISSING}", True),
        ("PUT", "/credentials/scoped/sandboxes/box", True),
        ("DELETE", "/credentials/scoped", False),
        ("GET", "/credentials", False),
        ("PATCH", "/credentials/global-key", False),
        ("DELETE", "/credentials/global-key", False),
    ],
)
def test_every_signed_in_role_reaches_its_own_credentials_and_nothing_else(
    role: LitellmUserRoles, method: str, route: str, allowed: bool
) -> None:
    assert _reaches(role, method, route) is allowed


def _reaches(role: LitellmUserRoles, method: str, route: str) -> bool:
    request: Final = Request({"type": "http", "method": method, "path": route, "headers": [], "query_string": b""})
    token: Final = UserAPIKeyAuth(user_id="bob", user_role=role)
    user: Final = LiteLLM_UserTable(user_id="bob", user_role=role.value)
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user, _user_role=role.value, route=route, request=request, valid_token=token, request_data={}
        )
    except ProxyException:
        return False
    return True


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("destination", {"sni": "other.example.com"}),
        ("destination", {"authority": "staging.example.com:8443"}),
        ("destination", {"scheme": "http"}),
        ("request", {"method": "POST"}),
        ("request", {"host": "other.example.com"}),
        ("request", {"path": "/orders/42?redirect=other"}),
        ("request", {"path": "/orders/%34%32"}),
        ("request", {"headers": {"authorization": "Bearer another-identity"}}),
        ("request", {"headers": {"x-api-key": "moyai-placeholder"}}),
        ("request", {"headers": {"x-http-method-override": "POST"}}),
        ("request", {"headers": {"cookie": "another-identity"}}),
    ],
)
def test_exchange_refuses_unapproved_operations(field: str, change: Mapping[str, object]) -> None:
    original: Final = _exchange().destination if field == "destination" else _exchange().request
    with pytest.raises(HTTPException) as failure:
        check_destination(_ORDERS, "42", _exchange().model_copy(update={field: original.model_copy(update=change)}))
    assert failure.value.status_code == 403


@pytest.mark.parametrize(
    ("name", "path"), [("other", "/orders/{id}"), ("other", "/orders/42"), ("orders", "/invoices")]
)
def test_reject_duplicate_or_overlapping_targets(monkeypatch: pytest.MonkeyPatch, name: str, path: str) -> None:
    with pytest.raises(ValidationError):
        Target(id="orders", host="staging.example.com", path="/orders/../tokens")
    other: Final = Target(id=name, host=_ORDERS.host, path=path)
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([_ORDERS.model_dump(), other.model_dump()]))
    with pytest.raises(HTTPException) as failure:
        registered_targets()
    assert failure.value.status_code == 503


def test_exchange_uses_the_gateway_base_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", raising=False)
    monkeypatch.delenv("LITELLM_CREDENTIAL_JWKS", raising=False)
    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example.com/")
    assert resolver_endpoint() is None
    monkeypatch.setenv("LITELLM_CREDENTIAL_JWKS", "https://sandbox.example.com/v1/credential-vault")
    assert resolver_endpoint() == "https://gateway.example.com"
    monkeypatch.setenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", "https://exchange.example.com")
    assert resolver_endpoint() == "https://exchange.example.com"
    monkeypatch.setenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", "http://exchange.example.com")
    assert resolver_endpoint() is None
    monkeypatch.setenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", "https://exchange.example.com")
    monkeypatch.setattr(targets, "find_spec", lambda name: None)
    assert resolver_endpoint() is None
