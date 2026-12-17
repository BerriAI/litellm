import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.credential_endpoints.exchange import (
    Destination,
    Exchange,
    Outbound,
    check_destination,
    router,
    verified,
)
from litellm.proxy.credential_endpoints.scoped import Member, members, repository
from litellm.proxy.credential_endpoints.targets import Target, registered_targets, resolver_endpoint

_ORDERS: Final = Target(id="orders", host="staging.example.com", path="/orders/{id}")
_SAVED: Final = "saved-value-" + "a" * 8
_MISSING: Final = "00000000-0000-0000-0000-000000000009"
_BOB: Final = {"x-user": "bob"}
_CAROL: Final = {"x-user": "carol"}
_ADMIN: Final = {"x-user": "alice", "x-role": LitellmUserRoles.PROXY_ADMIN.value}


class Database:
    def __init__(self) -> None:
        self.rows: Final[dict[str, dict[str, object]]] = {}
        self.grants: Final[dict[tuple[str, str], tuple[str, str | None]]] = {}

    async def create(
        self, credential_id: str, name: str, target: str, policy: str, encrypted: str, user: str, team: str | None,
        session: str | None,
    ) -> None:  # fmt: skip
        owner: Final = {"user_id": None if team else user, "team_id": team, "session_id": session}
        row: Final = {"id": credential_id, "name": name, "target": target, "policy": policy, "encrypted": encrypted}
        self.rows[credential_id] = {**row, **owner, "expires": "2030-01-01" if session else None}

    async def eligible(self, user: str, teams: Sequence[str], session: str | None) -> Sequence[Mapping[str, object]]:
        mine: Final = [row for row in self.rows.values() if row["user_id"] == user or row["team_id"] in teams]
        return [row for row in mine if row["session_id"] in (None, session)]

    def owned(self, credential_id: str, user: str, managed: Sequence[str]) -> bool:
        row: Final = self.rows.get(credential_id)
        return row is not None and (row["user_id"] == user or row["team_id"] in managed)

    async def rotate(self, credential_id: str, user: str, managed: Sequence[str], encrypted: str) -> bool:
        if self.owned(credential_id, user, managed):
            self.rows[credential_id]["encrypted"] = encrypted
            return True
        return False

    async def delete(self, credential_id: str, user: str, managed: Sequence[str]) -> bool:
        return self.owned(credential_id, user, managed) and bool(self.rows.pop(credential_id))

    async def grant(self, sandbox: str, user: str, credentials: Sequence[str], resources: Sequence[str]) -> None:
        for key in [key for key, held in self.grants.items() if (key[0], held[0]) == (sandbox, user)]:
            del self.grants[key]
        self.grants.update(
            {(sandbox, credential): (user, resource or None) for credential, resource in zip(credentials, resources)}
        )

    async def granted(self, sandbox: str, credential_id: str) -> Mapping[str, object] | None:
        held: Final = self.grants.get((sandbox, credential_id))
        row: Final = self.rows.get(credential_id)
        return {**row, "grantee": held[0], "resource": held[1]} if held and row else None


class Gateway:
    def __init__(self) -> None:
        self.teams: Final[dict[str, tuple[str, ...]]] = {"alice": ("red",), "bob": ("red",), "carol": ()}
        database: Final = Database()
        app: Final = FastAPI()
        app.include_router(router)
        app.dependency_overrides.update(
            {user_api_key_auth: self.signed_in, members: lambda: self.member, repository: lambda: database}
        )
        app.dependency_overrides[verified] = self.sandbox_request
        self.http: Final = TestClient(app)

    @staticmethod
    def signed_in(request: Request) -> UserAPIKeyAuth:
        role: Final = request.headers.get("x-role", LitellmUserRoles.INTERNAL_USER.value)
        return UserAPIKeyAuth(user_id=request.headers["x-user"], user_role=LitellmUserRoles(role))

    async def member(self, user_id: str | None, admin: bool) -> Member:
        if user_id not in self.teams:
            raise HTTPException(403, "Sign in with a LiteLLM account to use credentials.")
        return Member(user_id, self.teams[user_id], self.teams[user_id] if admin else ())

    @staticmethod
    async def sandbox_request(request: Request) -> Exchange:
        return Exchange.model_validate_json(await request.body())

    def save(self, headers: Mapping[str, str], **fields: str) -> str:
        body: Final = {"name": "Orders", "target": "orders", "value": _SAVED, **fields}
        response: Final = self.http.post("/scoped-credentials", json=body, headers=headers)
        assert response.status_code == 200, response.text
        return response.json()["id"]

    def listed(self, headers: Mapping[str, str], query: str = "") -> list[tuple[str, bool]]:
        body: Final = self.http.get(f"/scoped-credentials{query}", headers=headers).json()
        return [(item["id"], item["manage"]) for item in body["credentials"]]

    def grant(self, headers: Mapping[str, str], sandbox: str, *credentials: str, session: str | None = None) -> object:
        wanted: Final = [{"id": credential, "resource": "42"} for credential in credentials]
        body: Final = {"session_id": session, "credentials": wanted}
        response: Final = self.http.put(f"/scoped-credentials/sandboxes/{sandbox}", json=body, headers=headers)
        assert response.status_code == 200, response.text
        return response.json()["rules"]

    def resolve(
        self, sandbox: str, credential: str, path: str = "/orders/42", sent: Mapping[str, str] | None = None
    ) -> tuple[int, object]:
        request: Final = _exchange(path).request.model_copy(update={"headers": sent or {}})
        update: Final = {"subject": sandbox, "credential": f"cred-{credential}", "request": request}
        response: Final = self.http.post("/resolve", content=_exchange().model_copy(update=update).model_dump_json())
        return response.status_code, response.json().get("headers")


def _exchange(path: str = "/orders/42") -> Exchange:
    return Exchange(
        subject="sandbox",
        credential=f"cred-{_MISSING}",
        binding="binding",
        destination=Destination(scheme="https", authority="staging.example.com:443", sni="staging.example.com"),
        request=Outbound(method="GET", host="staging.example.com", path=path, headers={}),
    )


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> Iterator[Gateway]:
    monkeypatch.setenv("LITELLM_SALT_KEY", "unit-test-salt")
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([_ORDERS.model_dump()]))
    yield Gateway()


def test_granted_sandbox_gets_the_saved_header_for_the_approved_request_only(gateway: Gateway) -> None:
    saved: Final = gateway.save(_BOB)
    rules: Final = gateway.grant(_BOB, "box", saved, _MISSING)
    assert rules == [{"id": saved, "host": "staging.example.com", "method": "GET", "path": "/orders/42"}]
    header: Final = {"Authorization": f"Bearer {_SAVED}"}
    assert gateway.resolve("box", saved) == (200, header)
    assert gateway.resolve("box", saved, sent={"Authorization": "Bearer moyai-placeholder"}) == (200, header)
    assert gateway.resolve("box", saved, "/orders/43") == (403, None)
    assert gateway.resolve("another-box", saved) == (403, None)
    assert gateway.grant(_BOB, "box") == []
    assert gateway.resolve("box", saved) == (403, None)


def test_team_credential_is_used_by_teammates_and_managed_only_by_its_admin(gateway: Gateway) -> None:
    shared: Final = gateway.save(_ADMIN, team_id="red")
    assert gateway.listed(_BOB) == [(shared, False)]
    assert gateway.listed(_ADMIN) == [(shared, True)]
    assert gateway.listed(_CAROL) == []
    assert gateway.http.delete(f"/scoped-credentials/{shared}", headers=_BOB).status_code == 404
    assert gateway.grant(_CAROL, "box", shared) == []
    assert gateway.http.delete(f"/scoped-credentials/{shared}", headers=_ADMIN).status_code == 200
    assert gateway.listed(_BOB) == []


@pytest.mark.parametrize(
    ("headers", "fields"),
    [(_BOB, {"team_id": "red"}), (_ADMIN, {"team_id": "blue"}), (_ADMIN, {"team_id": "red", "session_id": "s1"})],
)
def test_team_credential_needs_an_admin_on_that_team_and_is_never_session_only(
    gateway: Gateway, headers: Mapping[str, str], fields: Mapping[str, str]
) -> None:
    body: Final = {"name": "Orders", "target": "orders", "value": _SAVED, **fields}
    assert gateway.http.post("/scoped-credentials", json=body, headers=headers).status_code == 403


def test_session_credential_is_offered_and_granted_only_in_its_session(gateway: Gateway) -> None:
    temporary: Final = gateway.save(_BOB, session_id="s1")
    assert gateway.listed(_BOB, "?session_id=s1") == [(temporary, True)]
    assert gateway.listed(_BOB, "?session_id=s2") == []
    assert gateway.listed(_BOB) == []
    assert gateway.grant(_BOB, "box", temporary, session="s2") == []
    assert gateway.resolve("box", temporary) == (403, None)


def test_resolve_stops_once_the_grantee_leaves_the_team(gateway: Gateway) -> None:
    shared: Final = gateway.save(_ADMIN, team_id="red")
    gateway.grant(_BOB, "box", shared)
    assert gateway.resolve("box", shared)[0] == 200
    gateway.teams["bob"] = ()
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
    path: Final = f"/scoped-credentials/{saved}"
    assert gateway.http.patch(path, json={"value": rotated}, headers=_CAROL).status_code == 404
    assert gateway.http.patch(path, json={"value": "two\nlines"}, headers=_BOB).status_code == 400
    assert gateway.http.patch(path, json={"value": rotated}, headers=_BOB).status_code == 200
    assert gateway.resolve("box", saved) == (200, {"Authorization": f"Bearer {rotated}"})


def test_user_without_a_gateway_account_is_refused(gateway: Gateway) -> None:
    assert gateway.http.get("/scoped-credentials", headers={"x-user": "stranger"}).status_code == 403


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


@pytest.mark.parametrize("path", ["/orders/{id}", "/orders/42"])
def test_reject_duplicate_or_overlapping_targets(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    with pytest.raises(ValidationError):
        Target(id="orders", host="staging.example.com", path="/orders/../tokens")
    other: Final = Target(id="other", host=_ORDERS.host, path=path)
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
