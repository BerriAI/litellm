import json
import sys
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from opensandbox.resolver_auth import VerifyError
from pydantic import ValidationError

from litellm.proxy._types import LiteLLM_TeamTable, LiteLLM_UserTable, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.credential_endpoints import exchange, scoped
from litellm.proxy.credential_endpoints.exchange import Destination, Exchange, Outbound, check_destination, router
from litellm.proxy.credential_endpoints.targets import Target, registered_targets, resolver_endpoint
from litellm.repositories.scoped_credentials_repository import EligibleCredential, GrantedCredential

_ORDERS: Final = Target(id="orders", host="staging.example.com", path="/orders/{id}")
_SAVED: Final = "saved-value-" + "a" * 8
_MISSING: Final = "00000000-0000-0000-0000-000000000009"
_BOB: Final = {"x-user": "bob", "x-team": "red"}
_CAROL: Final = {"x-user": "carol"}
_ADMIN: Final = {"x-user": "alice", "x-team": "red", "x-role": LitellmUserRoles.PROXY_ADMIN.value}


class CredentialStore:
    """Route fixture. Locking, expiry, deletion and live membership are tested against PostgreSQL."""

    def __init__(self) -> None:
        self.rows: Final[dict[str, EligibleCredential]] = {}
        self.values: Final[dict[str, str]] = {}
        self.sessions: Final[dict[str, str | None]] = {}
        self.grants: Final[dict[tuple[str, str], tuple[str, str | None]]] = {}

    async def create(
        self,
        *,
        credential_id: str,
        name: str,
        target: str,
        policy: str,
        encrypted: str,
        user: str,
        team: str | None,
        session: str | None,
    ) -> None:
        self.rows[credential_id] = EligibleCredential(
            id=credential_id,
            name=name,
            target=target,
            policy=policy,
            user_id=user if team is None else None,
            team_id=team,
            expires="2030-01-01" if session else None,
        )
        self.values[credential_id] = encrypted
        self.sessions[credential_id] = session

    async def eligible(self, user: str, team: str | None, session: str | None) -> tuple[EligibleCredential, ...]:
        return tuple(
            row
            for row in self.rows.values()
            if self.sessions[row.id] in (None, session)
            and (row.user_id == user or (team is not None and row.team_id == team))
        )

    def owned(self, key: str, user: str, managed: str | None) -> bool:
        row: Final = self.rows.get(key)
        return row is not None and (row.user_id == user or (managed is not None and row.team_id == managed))

    async def rotate(self, key: str, user: str, managed: str | None, encrypted: str) -> bool:
        if not self.owned(key, user, managed):
            return False
        self.values[key] = encrypted
        return True

    async def delete(self, key: str, user: str, managed: str | None) -> bool:
        return self.owned(key, user, managed) and bool(self.rows.pop(key))

    async def grant(self, sandbox: str, user: str, wanted: Mapping[str, str | None]) -> tuple[str, ...]:
        for key, (owner, _) in tuple(self.grants.items()):
            if key[0] == sandbox and owner == user:
                del self.grants[key]
        for credential, resource in wanted.items():
            self.grants.setdefault((sandbox, credential), (user, resource))
        return tuple(credential for credential in wanted if self.grants[(sandbox, credential)][0] == user)

    async def granted(self, sandbox: str, credential: str) -> GrantedCredential | None:
        grant: Final = self.grants.get((sandbox, credential))
        row: Final = self.rows.get(credential)
        if not grant or not row:
            return None
        return GrantedCredential(
            **row.model_dump(), encrypted=self.values[credential], grantee=grant[0], resource=grant[1]
        )


class Sandboxes:
    """Stands in for OpenSandbox's caller check. A test token is the id of the sandbox it was issued to."""

    @staticmethod
    def verify_caller(credential: str, *, document_subject: str) -> str:
        if not credential:
            raise VerifyError("missing_credential")
        return credential


class Gateway:
    def __init__(self) -> None:
        self.teams: Final[dict[str, list[str]]] = {
            "alice": ["red"],
            "bob": ["red", "blue"],
            "carol": [],
            "dana": ["red"],
        }
        self.database: Final = CredentialStore()
        app: Final = FastAPI()
        app.include_router(router)
        self.app: Final = app
        app.dependency_overrides.update(
            {
                user_api_key_auth: self.signed_in,
                scoped.repository: lambda: self.database,
                scoped.user_record: self.user,
                exchange.configured_verifier: Sandboxes,
                scoped.selected_team: self.team,
            }
        )
        self.http: Final = TestClient(app)

    @staticmethod
    def signed_in(request: Request) -> UserAPIKeyAuth:
        role: Final = request.headers.get("x-role", LitellmUserRoles.INTERNAL_USER.value)
        return UserAPIKeyAuth(
            user_id=request.headers["x-user"], team_id=request.headers.get("x-team"), user_role=LitellmUserRoles(role)
        )

    @staticmethod
    async def team(request: Request) -> LiteLLM_TeamTable | None:
        team: Final = request.headers.get("x-team")
        if not team:
            return None
        return LiteLLM_TeamTable.model_validate(
            {"team_id": team, "members_with_roles": [{"user_id": "dana", "role": "admin"}]}
        )

    async def user(self, request: Request) -> LiteLLM_UserTable | str:
        user_id: Final = request.headers["x-user"]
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
    yield Gateway()


def test_granted_sandbox_gets_the_saved_header_for_the_approved_request_only(gateway: Gateway) -> None:
    saved: Final = gateway.save(_BOB)
    rules: Final = gateway.grant(_BOB, "box", saved, _MISSING)
    assert rules == [{"id": saved, "host": "staging.example.com", "method": "GET", "path": "/orders/42"}]
    header: Final = {"Authorization": f"Bearer {_SAVED}"}
    assert gateway.resolve("box", saved) == (200, header)
    assert gateway.resolve("box", saved, sent={"Authorization": "Bearer litellm-placeholder"}) == (200, header)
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
    del gateway.app.dependency_overrides[exchange.configured_verifier]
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
    assert gateway.grant(_ADMIN, "box", shared) == []
    gateway.grant(_ADMIN, "box")
    assert gateway.resolve("box", shared)[0] == 200
    assert gateway.http.delete(f"/credentials/scoped/{shared}", headers=_ADMIN).status_code == 200
    assert gateway.resolve("box", shared) == (403, None)
    assert gateway.listed(_BOB) == []


def test_account_with_multiple_teams_uses_only_the_selected_team(gateway: Gateway) -> None:
    admin: Final = {"x-user": "dana", "x-team": "red"}
    shared: Final = gateway.save(admin, team_id="red")
    assert gateway.listed(admin) == [(shared, True)]
    for headers in ({"x-user": "bob"}, {"x-user": "bob", "x-team": "blue"}):
        assert gateway.listed(headers) == []
        assert gateway.grant(headers, "box", shared) == []
    assert gateway.resolve("box", shared) == (403, None)
    assert gateway.listed(_BOB) == [(shared, False)]
    assert gateway.http.delete(f"/credentials/scoped/{shared}", headers=admin).status_code == 200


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
        ("DELETE", "/credentials/scoped/production", False),
        ("PATCH", "/credentials/scoped/production", False),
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
    monkeypatch.setitem(sys.modules, "opensandbox", None)
    assert resolver_endpoint() is None
