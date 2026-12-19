from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import jwt
import pytest
import yaml

from tests.integration._support.client import JSON_OBJECT, Gateway, gateway_from_environment
from tests.integration._support.database import read_rows
from tests.integration._support.process import OwnedProxy, owned_proxy_process
from tests.integration._support.tls import server_context, write_self_signed_cert
from tests.integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = [pytest.mark.timeout(300), pytest.mark.shares_worker_state]

CLIENT_ID: Final = "integration-entra-federated-client"
TENANT: Final = "integration-entra-federated-tenant"
IDENTITY_CLIENT_ID: Final = "22222222-2222-4222-8222-222222222222"
ASSERTION_TYPE: Final = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
EXCHANGE_AUDIENCE: Final = "api://AzureADTokenExchange"
WRONG_AUDIENCE_CODE: Final = 700212
GENERIC_FAILURE: Final = "Microsoft SSO token exchange failed"


@dataclass
class Entra:
    wire: Wire
    accepted_assertions: set[str] = field(default_factory=set)
    token_requests: list[Request] = field(default_factory=list)
    identity_requests: list[Request] = field(default_factory=list)
    authorize_scopes: list[str] = field(default_factory=list)
    profile_id: str = ""
    group_id: str = ""


def _profile_email(profile_id: str) -> str:
    return f"{profile_id}@federated.example.com"


def _token_reply(entra: Entra, request: Request) -> Reply:
    entra.token_requests.append(request)
    assertion: Final = parse_qs(request.body.decode()).get("client_assertion", [""])[0]
    if assertion not in entra.accepted_assertions:
        return Reply(
            status=401,
            body=json.dumps(
                {
                    "error": "invalid_client",
                    "error_description": f"AADSTS{WRONG_AUDIENCE_CODE}: no matching federated identity for {assertion}",
                    "error_codes": [WRONG_AUDIENCE_CODE],
                }
            ).encode(),
        )
    id_token: Final = jwt.encode({"roles": ["proxy_admin"], "oid": entra.profile_id}, "k" * 32, algorithm="HS256")
    return Reply(
        body=json.dumps(
            {
                "access_token": f"graph-{entra.profile_id}",
                "token_type": "Bearer",
                "expires_in": 3600,
                "id_token": id_token,
            }
        ).encode()
    )


def _identity_reply(entra: Entra, request: Request) -> Reply:
    entra.identity_requests.append(request)
    token: Final = f"managed-identity-assertion-{len(entra.identity_requests)}-{uuid.uuid4().hex}"
    entra.accepted_assertions.add(token)
    return Reply(
        body=json.dumps(
            {
                "access_token": token,
                "expires_on": str(int(time.time()) + 3600),
                "resource": EXCHANGE_AUDIENCE,
                "token_type": "Bearer",
            }
        ).encode()
    )


def _entra_reply(entra: Entra, request: Request) -> Reply:
    target: Final = urlparse(request.target)
    if target.path == "/authorize":
        query: Final = parse_qs(target.query)
        entra.authorize_scopes.append(query.get("scope", [""])[0])
        state: Final = {"state": query["state"][0]} if "state" in query else {}
        location: Final = f"{query['redirect_uri'][0]}?{urlencode({'code': f'code-{uuid.uuid4().hex}', **state})}"
        return Reply(status=302, body=b"", headers={"location": location})
    if target.path == "/token":
        return _token_reply(entra, request)
    if target.path == "/identity":
        return _identity_reply(entra, request)
    if request.headers.get("authorization") != f"Bearer graph-{entra.profile_id}":
        return Reply(status=401, body=b'{"error":{"code":"InvalidAuthenticationToken"}}')
    if target.path == "/v1.0/me":
        email: Final = _profile_email(entra.profile_id)
        return Reply(
            body=json.dumps(
                {
                    "id": entra.profile_id,
                    "userPrincipalName": email,
                    "mail": email,
                    "displayName": "Federated User",
                    "givenName": "Federated",
                    "surname": "User",
                }
            ).encode()
        )
    if target.path.startswith("/v1.0/me/memberOf"):
        return Reply(body=json.dumps({"value": [{"id": entra.group_id}]}).encode())
    return Reply(status=404, body=b'{"error":{"code":"Request_ResourceNotFound"}}')


@pytest.fixture(scope="module")
def gateway_module() -> Iterator[Gateway]:
    with gateway_from_environment() as value:
        yield value


@pytest.fixture(scope="module")
def certificate(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return write_self_signed_cert(tmp_path_factory.mktemp("entra-federated-tls"))


@pytest.fixture(scope="module")
def entra(certificate: tuple[Path, Path]) -> Iterator[Entra]:
    box: Final[list[Entra]] = []
    with wire_server(lambda request: _entra_reply(box[0], request), tls=server_context(*certificate)) as wire:
        box.append(Entra(wire=wire))
        yield box[0]


def _config(directory: Path) -> Path:
    stock: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = directory / "federated_sso_config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **stock,
                "general_settings": {**stock["general_settings"], "disable_password_login_when_sso_enabled": True},
            }
        )
    )
    return config


def _federated_environment(entra: Entra, certificate: Path, method: str) -> dict[str, str]:
    return {
        "MICROSOFT_CLIENT_ID": CLIENT_ID,
        "MICROSOFT_TENANT": TENANT,
        "MICROSOFT_CLIENT_AUTH_METHOD": method,
        "MICROSOFT_AUTHORIZATION_ENDPOINT": f"{entra.wire.url}/authorize",
        "MICROSOFT_TOKEN_ENDPOINT": f"{entra.wire.url}/token",
        "MICROSOFT_USERINFO_ENDPOINT": f"{entra.wire.url}/v1.0/me",
        "MICROSOFT_GRAPH_ENDPOINT": f"{entra.wire.url}/v1.0",
        "SSL_CERT_FILE": str(certificate),
        "REQUESTS_CA_BUNDLE": str(certificate),
    }


REMOVED: Final = ("MICROSOFT_CLIENT_SECRET", "GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "PROXY_BASE_URL")


@pytest.fixture(scope="module")
def projected_token_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("entra-projected") / "azure-identity-token"


@pytest.fixture(scope="module")
def projected(
    entra: Entra,
    certificate: tuple[Path, Path],
    projected_token_file: Path,
    gateway_module: Gateway,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[OwnedProxy]:
    projected_token_file.write_text(f"projected-boot-{uuid.uuid4().hex}")
    directory: Final = tmp_path_factory.mktemp("entra-federated-projected")
    with owned_proxy_process(
        gateway_module,
        directory,
        {
            **_federated_environment(entra, certificate[0], "projected_token"),
            "AZURE_FEDERATED_TOKEN_FILE": str(projected_token_file),
            "ENABLE_SSO_DEBUG": "true",
        },
        config=_config(directory),
        remove_environment=REMOVED,
        workers=2,
    ) as owned:
        yield owned


@pytest.fixture(scope="module")
def managed_identity(
    entra: Entra, certificate: tuple[Path, Path], gateway_module: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("entra-federated-managed-identity")
    with owned_proxy_process(
        gateway_module,
        directory,
        {
            **_federated_environment(entra, certificate[0], "managed_identity"),
            "MICROSOFT_MANAGED_IDENTITY_CLIENT_ID": IDENTITY_CLIENT_ID,
            "IDENTITY_ENDPOINT": f"{entra.wire.url}/identity",
            "IDENTITY_HEADER": f"identity-header-{uuid.uuid4().hex}",
        },
        config=_config(directory),
        remove_environment=(*REMOVED, "AZURE_FEDERATED_TOKEN_FILE", "AZURE_CLIENT_ID"),
        workers=2,
    ) as owned:
        yield owned


def _new_identity(entra: Entra, gateway: Gateway) -> str:
    entra.profile_id = f"federated-{uuid.uuid4().hex}"
    entra.group_id = f"entra-group-{uuid.uuid4().hex}"
    created: Final = gateway.request("POST", "/team/new", {"team_id": entra.group_id, "team_alias": entra.group_id})
    assert created.status_code == 200, created.text
    return entra.profile_id


def _sign_in(proxy: Gateway, entra: Entra, entry: str = "/sso/key/generate") -> httpx.Response:
    with httpx.Client(follow_redirects=False, trust_env=False, timeout=30, verify=False) as browser:
        login: Final = browser.get(f"{str(proxy.client.base_url).rstrip('/')}{entry}")
        assert login.is_redirect, f"{login.status_code} {login.text}"
        authorize: Final = login.headers["location"]
        assert authorize.startswith(f"{entra.wire.url}/authorize?"), authorize
        assert "client_assertion" not in authorize
        at_idp: Final = browser.get(authorize)
        assert at_idp.status_code == 302, f"{at_idp.status_code} {at_idp.text}"
        return browser.get(at_idp.headers["location"])


def _token_form(request: Request) -> Mapping[str, list[str]]:
    return parse_qs(request.body.decode())


def _readiness(proxy: Gateway) -> httpx.Response:
    return proxy.request("GET", "/sso/readiness")


def _password_login(proxy: Gateway) -> httpx.Response:
    return proxy.client.post("/v2/login", json={"username": "admin", "password": proxy.key})


def _env_credential_login_warning(proxy: Gateway) -> object:
    details: Final = proxy.request("GET", "/health/readiness/details")
    assert details.status_code == 200, details.text
    return JSON_OBJECT.validate_json(details.content)["show_env_credential_login_warning"]


def _stored_user(profile_id: str) -> list[dict[str, object]]:
    return read_rows('SELECT user_role, teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (profile_id,))


def _projected_sign_in(projected: OwnedProxy, entra: Entra, token_file: Path, rotation: int) -> str:
    assertion: Final = f"projected-{rotation}-{uuid.uuid4().hex}"
    token_file.write_text(f"{assertion}\n")
    entra.accepted_assertions.add(assertion)
    callback: Final = _sign_in(projected.gateway, entra)
    assert callback.is_redirect, f"{callback.status_code} {callback.text}"
    assert callback.cookies.get("token") is not None
    token_request: Final = entra.token_requests[-1]
    assert "authorization" not in token_request.headers
    form: Final = _token_form(token_request)
    assert set(form) == {"grant_type", "code", "redirect_uri", "client_id", "client_assertion_type", "client_assertion"}
    assert form["client_assertion"] == [assertion]
    assert form["client_assertion_type"] == [ASSERTION_TYPE]
    assert form["client_id"] == [CLIENT_ID]
    assert "offline_access" not in entra.authorize_scopes[-1].split()
    return assertion


def test_projected_token_signs_in_with_the_current_file_as_client_assertion(
    projected: OwnedProxy, entra: Entra, projected_token_file: Path
) -> None:
    readiness: Final = _readiness(projected.gateway)
    assert readiness.status_code == 200, readiness.text
    assert JSON_OBJECT.validate_json(readiness.content)["status"] == "healthy", readiness.text
    profile_id: Final = _new_identity(entra, projected.gateway)
    sent: Final = tuple(_projected_sign_in(projected, entra, projected_token_file, rotation) for rotation in (1, 2))
    assert len(set(sent)) == 2
    stored: Final = _stored_user(profile_id)
    assert len(stored) == 1, stored
    assert stored[0]["user_role"] == "proxy_admin"
    assert stored[0]["teams"] == [entra.group_id]
    proxy_log: Final = projected.log.read_text(errors="replace")
    assert "client_assertion" not in proxy_log
    assert "projected-1-" not in proxy_log and "projected-2-" not in proxy_log


def test_projected_token_disables_password_login(projected: OwnedProxy) -> None:
    response: Final = _password_login(projected.gateway)
    assert response.status_code == 403, f"{response.status_code} {response.text}"
    assert _env_credential_login_warning(projected.gateway) is False


def test_sso_debug_callback_exchanges_the_projected_token(
    projected: OwnedProxy, entra: Entra, projected_token_file: Path
) -> None:
    profile_id: Final = _new_identity(entra, projected.gateway)
    assertion: Final = f"projected-debug-{uuid.uuid4().hex}"
    projected_token_file.write_text(assertion)
    entra.accepted_assertions.add(assertion)
    callback: Final = _sign_in(projected.gateway, entra, "/sso/debug/login")
    assert callback.status_code == 200, f"{callback.status_code} {callback.text}"
    assert _profile_email(profile_id) in callback.text
    assert assertion not in callback.text
    assert _token_form(entra.token_requests[-1])["client_assertion"] == [assertion]
    assert "debug/callback" in _token_form(entra.token_requests[-1])["redirect_uri"][0]


def test_rejected_assertion_returns_a_generic_401_and_logs_only_the_entra_codes(
    projected: OwnedProxy, entra: Entra, projected_token_file: Path
) -> None:
    profile_id: Final = _new_identity(entra, projected.gateway)
    rejected: Final = f"wrong-audience-{uuid.uuid4().hex}"
    projected_token_file.write_text(rejected)
    before: Final = len(entra.token_requests)
    callback: Final = _sign_in(projected.gateway, entra)
    assert callback.status_code == 401, f"{callback.status_code} {callback.text}"
    assert JSON_OBJECT.validate_json(callback.content) == {"detail": GENERIC_FAILURE}
    assert callback.cookies.get("token") is None
    assert len(entra.token_requests) == before + 1
    assert _token_form(entra.token_requests[-1])["client_assertion"] == [rejected]
    assert _stored_user(profile_id) == []
    proxy_log: Final = projected.log.read_text(errors="replace")
    assert f"AADSTS error codes ({WRONG_AUDIENCE_CODE},)" in proxy_log
    assert rejected not in proxy_log
    projected_token_file.write_text(f"projected-restored-{uuid.uuid4().hex}")


@pytest.mark.parametrize("content", ["", " \n"])
def test_unusable_projected_token_file_reports_unready_and_keeps_password_login(
    content: str, projected: OwnedProxy, entra: Entra, projected_token_file: Path
) -> None:
    projected_token_file.write_text(content)
    try:
        readiness: Final = _readiness(projected.gateway)
        assert readiness.status_code == 503, readiness.text
        detail: Final = JSON_OBJECT.validate_json(readiness.content)["detail"]
        assert isinstance(detail, Mapping), readiness.text
        assert detail["missing_environment_variables"] == ["AZURE_FEDERATED_TOKEN_FILE"], readiness.text
        assert _password_login(projected.gateway).status_code == 200
        assert _env_credential_login_warning(projected.gateway) is True
        before: Final = len(entra.token_requests)
        callback: Final = _sign_in(projected.gateway, entra)
        assert callback.status_code == 401, f"{callback.status_code} {callback.text}"
        assert len(entra.token_requests) == before
    finally:
        projected_token_file.write_text(f"projected-restored-{uuid.uuid4().hex}")


def test_managed_identity_signs_in_with_the_identity_token_as_client_assertion(
    managed_identity: OwnedProxy, entra: Entra
) -> None:
    readiness: Final = _readiness(managed_identity.gateway)
    assert readiness.status_code == 200, readiness.text
    assert _password_login(managed_identity.gateway).status_code == 403
    profile_id: Final = _new_identity(entra, managed_identity.gateway)
    callback: Final = _sign_in(managed_identity.gateway, entra)
    assert callback.is_redirect, f"{callback.status_code} {callback.text}"
    assert callback.cookies.get("token") is not None
    identity_query: Final = parse_qs(urlparse(entra.identity_requests[-1].target).query)
    assert identity_query["resource"] == [EXCHANGE_AUDIENCE]
    assert identity_query["client_id"] == [IDENTITY_CLIENT_ID]
    token_request: Final = entra.token_requests[-1]
    assert "authorization" not in token_request.headers
    form: Final = _token_form(token_request)
    assert "client_secret" not in form
    assert form["client_assertion_type"] == [ASSERTION_TYPE]
    assert form["client_assertion"][0].startswith("managed-identity-assertion-")
    stored: Final = _stored_user(profile_id)
    assert len(stored) == 1, stored
    assert stored[0]["user_role"] == "proxy_admin"
    assert stored[0]["teams"] == [entra.group_id]
    assert "managed-identity-assertion-" not in managed_identity.log.read_text(errors="replace")
