import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from opensandbox.resolver_auth import CredentialVaultCallerAuth, VerifyError
from pydantic import ValidationError

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_TeamTable, LiteLLM_UserTable, LitellmUserRoles, Member, UserAPIKeyAuth
from litellm.proxy.credential_endpoints import exchange, scoped
from litellm.proxy.credential_endpoints.exchange import Destination, Exchange, Outbound, check_destination, router
from litellm.proxy.credential_endpoints.targets import Target, registered_targets, resolver_endpoint
from litellm.proxy.management.teams.authz import TeamAccess
from litellm.proxy.management.teams.dependencies import get_team_access
from litellm.repositories.credentials_repository import CredentialScope

_ORDERS: Final = Target(id="orders", host="staging.example.com", path="/orders/{id}")
_MISSING: Final = "00000000-0000-0000-0000-000000000009"


def _exchange() -> Exchange:
    return Exchange(
        subject="sandbox",
        credential=f"cred-{_MISSING}",
        destination=Destination(scheme="https", authority="staging.example.com:443", sni="staging.example.com"),
        request=Outbound(method="GET", host="staging.example.com", path="/orders/42", headers={}),
    )


@pytest.mark.parametrize(("user", "status"), [(None, 403), ("no_active_key", 403), ("unavailable", 503)])
async def test_unavailable_storage_is_distinct_from_an_inactive_account(user: str | None, status: int) -> None:
    with pytest.raises(HTTPException) as failure:
        await scoped.member(UserAPIKeyAuth(), user, None, get_team_access())
    assert failure.value.status_code == status


@pytest.mark.parametrize(
    ("role", "member_role", "managed"),
    [
        (LitellmUserRoles.INTERNAL_USER, "user", None),
        (LitellmUserRoles.INTERNAL_USER, "admin", "red"),
        (LitellmUserRoles.PROXY_ADMIN, "user", "red"),
    ],
)
async def test_only_admins_can_manage_the_selected_team(
    role: LitellmUserRoles, member_role: str, managed: str | None
) -> None:
    auth: Final = UserAPIKeyAuth(user_id="bob", user_role=role, team_id="red")
    user: Final = LiteLLM_UserTable(user_id="bob", teams=["blue", "red"])
    team: Final = LiteLLM_TeamTable.model_validate(
        {"team_id": "red", "members_with_roles": [{"user_id": "bob", "role": member_role}]}
    )
    assert await scoped.member(auth, user, team, get_team_access()) == CredentialScope("bob", "red", managed)
    for unavailable in (None, team.model_copy(update={"blocked": True})):
        with pytest.raises(HTTPException) as failure:
            await scoped.member(auth, user, unavailable, get_team_access())
        assert failure.value.status_code == 403


class _NorthAdmins:
    async def is_org_admin(self, user_id: str, organization_id: str) -> bool:
        return organization_id == "north"


@pytest.mark.parametrize(
    ("role", "organization", "managed_organization"),
    [
        (LitellmUserRoles.INTERNAL_USER, "south", None),
        (LitellmUserRoles.INTERNAL_USER, "north", "north"),
        (LitellmUserRoles.PROXY_ADMIN, "south", "south"),
    ],
)
async def test_only_organization_and_proxy_admins_can_manage_the_selected_teams_organization(
    role: LitellmUserRoles, organization: str, managed_organization: str | None
) -> None:
    auth: Final = UserAPIKeyAuth(user_id="bob", user_role=role, team_id="red")
    user: Final = LiteLLM_UserTable(user_id="bob", teams=["red"])
    team_admin: Final = [Member(user_id="bob", role="admin")]
    team: Final = LiteLLM_TeamTable(team_id="red", organization_id=organization, members_with_roles=team_admin)
    scope: Final = await scoped.member(auth, user, team, TeamAccess(_NorthAdmins()))
    assert scope == CredentialScope("bob", "red", "red", organization, managed_organization)


def test_exchange_requires_a_configured_verifier_and_matching_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    app: Final = FastAPI()
    app.include_router(router)
    http: Final = TestClient(app)
    body: Final = _exchange().model_dump()
    monkeypatch.delenv("LITELLM_CREDENTIAL_JWKS", raising=False)
    assert http.post("/resolve", json=body).status_code == 404
    verifier: Final = Mock(spec=CredentialVaultCallerAuth)
    app.dependency_overrides[exchange.configured_verifier] = lambda: verifier
    assert http.post("/resolve", json={}).status_code == 400
    verifier.verify_caller.return_value = "another-box"
    assert http.post("/resolve", json=body).status_code == 403
    verifier.verify_caller.side_effect = VerifyError("missing_credential")
    assert http.post("/resolve", json=body).status_code == 401


def test_resolver_refuses_an_oversized_body_before_checking_the_caller() -> None:
    response: Final = TestClient(proxy_server.app).post("/resolve", content=b" " * (1024 * 1024 + 1))
    assert response.status_code == 413, response.text


def test_a_changed_jwks_ca_path_builds_a_new_verifier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rotated: Final = tmp_path / "rotated"
    rotated.mkdir()
    monkeypatch.setenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", "https://exchange.example.com")
    monkeypatch.setenv("LITELLM_CREDENTIAL_JWKS", "https://sandbox.example.com/v1/credential-vault")
    monkeypatch.setenv("LITELLM_CREDENTIAL_JWKS_CA", str(tmp_path))
    first: Final = exchange.configured_verifier()
    assert exchange.configured_verifier() is first
    monkeypatch.setenv("LITELLM_CREDENTIAL_JWKS_CA", str(rotated))
    assert exchange.configured_verifier() is not first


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
