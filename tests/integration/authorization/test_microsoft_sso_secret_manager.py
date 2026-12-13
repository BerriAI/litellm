from __future__ import annotations

import base64
import json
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
from tests.integration._support.process import OwnedProxy, owned_proxy_process
from tests.integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = [pytest.mark.timeout(300), pytest.mark.shares_worker_state]

CLIENT_ID: Final = "integration-entra-sm-client"
TENANT: Final = "integration-entra-sm-tenant"


@dataclass
class SecretStore:
    wire: Wire
    secrets: dict[str, str]
    requested_ids: list[str] = field(default_factory=list)


@dataclass
class EntraIdp:
    wire: Wire
    expected_secret: str
    seen_token_secrets: list[str] = field(default_factory=list)


def _aws_secrets_manager_reply(secrets: dict[str, str], requested_ids: list[str], request: Request) -> Reply:
    target: Final = request.headers.get("x-amz-target", "")
    if target != "secretsmanager.GetSecretValue":
        return Reply(status=400, body=b'{"__type":"UnknownOperationException"}')
    payload: Final = JSON_OBJECT.validate_json(request.body)
    secret_id: Final = payload.get("SecretId")
    if not isinstance(secret_id, str):
        return Reply(status=400, body=b'{"__type":"ValidationException"}')
    requested_ids.append(secret_id)
    value: Final = secrets.get(secret_id)
    if value is None:
        return Reply(
            status=400,
            body=json.dumps(
                {
                    "__type": "ResourceNotFoundException",
                    "message": f"Secrets Manager can't find the specified secret: {secret_id}",
                }
            ).encode(),
        )
    return Reply(body=json.dumps({"Name": secret_id, "SecretString": value}).encode())


def _extract_token_secret(request: Request) -> str | None:
    auth_header: Final = request.headers.get("authorization", "")
    if auth_header.startswith("Basic "):
        decoded: Final = base64.b64decode(auth_header.removeprefix("Basic ")).decode()
        _, _, secret = decoded.partition(":")
        return secret
    form: Final = parse_qs(request.body.decode())
    secrets: Final = form.get("client_secret")
    return secrets[0] if secrets else None


def _entra_reply(idp: EntraIdp, request: Request) -> Reply:
    target: Final = urlparse(request.target)
    if target.path == "/authorize":
        query: Final = parse_qs(target.query)
        code: Final = f"code-{uuid.uuid4().hex}"
        state: Final = {"state": query["state"][0]} if "state" in query else {}
        location: Final = f"{query['redirect_uri'][0]}?{urlencode({'code': code, **state})}"
        return Reply(status=302, body=b"", headers={"location": location})
    if target.path == "/token":
        presented: Final = _extract_token_secret(request)
        if presented is not None:
            idp.seen_token_secrets.append(presented)
        if presented != idp.expected_secret:
            return Reply(status=401, body=b'{"error":"invalid_client","error_description":"wrong client secret"}')
        token: Final = f"entra-access-{uuid.uuid4().hex}"
        return Reply(body=json.dumps({"access_token": token, "token_type": "Bearer", "expires_in": 3600}).encode())
    if target.path == "/v1.0/me":
        email: Final = "sm-user@example.com"
        return Reply(
            body=json.dumps(
                {
                    "id": "sm-user-oid-1",
                    "userPrincipalName": email,
                    "mail": email,
                    "displayName": "Secret Manager User",
                    "givenName": "Secret",
                    "surname": "User",
                }
            ).encode()
        )
    if target.path.startswith("/v1.0/me/memberOf"):
        return Reply(body=b'{"value": []}')
    return Reply(status=404, body=b'{"error":{"code":"Request_ResourceNotFound"}}')


def _proxy_url(proxy: Gateway) -> str:
    return str(proxy.client.base_url).rstrip("/")


def _write_sm_config(directory: Path, *, disable_password_login: bool) -> Path:
    base_config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    general: Final = dict(base_config.get("general_settings") or {})
    general["key_management_system"] = "aws_secret_manager"
    general["key_management_settings"] = {
        "access_mode": "read_only",
        "hosted_keys": ["MICROSOFT_CLIENT_SECRET"],
    }
    if disable_password_login:
        general["disable_password_login_when_sso_enabled"] = True
    base_config["general_settings"] = general
    config_path: Final = directory / "sm_sso_config.yaml"
    config_path.write_text(yaml.safe_dump(base_config))
    return config_path


def _base_entra_env(entra_url: str, aws_url: str) -> dict[str, str]:
    return {
        "MICROSOFT_CLIENT_ID": CLIENT_ID,
        "MICROSOFT_TENANT": TENANT,
        "MICROSOFT_AUTHORIZATION_ENDPOINT": f"{entra_url}/authorize",
        "MICROSOFT_TOKEN_ENDPOINT": f"{entra_url}/token",
        "MICROSOFT_USERINFO_ENDPOINT": f"{entra_url}/v1.0/me",
        "MICROSOFT_GRAPH_ENDPOINT": f"{entra_url}/v1.0",
        "OAUTHLIB_INSECURE_TRANSPORT": "1",
        "AWS_REGION_NAME": "us-east-1",
        "AWS_ACCESS_KEY_ID": f"test-access-{uuid.uuid4().hex}",
        "AWS_SECRET_ACCESS_KEY": f"test-secret-{uuid.uuid4().hex}",
        "AWS_BEDROCK_RUNTIME_ENDPOINT": aws_url,
    }


def _run_microsoft_login(proxy: Gateway, entra_url: str) -> httpx.Response:
    with httpx.Client(follow_redirects=False, trust_env=False, timeout=30) as browser:
        login: Final = browser.get(f"{_proxy_url(proxy)}/sso/key/generate")
        assert login.is_redirect, f"{login.status_code} {login.text}"
        authorize: Final = login.headers["location"]
        assert authorize.startswith(f"{entra_url}/authorize?"), authorize
        at_idp: Final = browser.get(authorize)
        assert at_idp.status_code == 302, f"{at_idp.status_code} {at_idp.text}"
        return browser.get(at_idp.headers["location"])


@pytest.fixture(scope="module")
def gateway_module() -> Iterator[Gateway]:
    with gateway_from_environment() as value:
        yield value


@pytest.fixture(scope="module")
def sm_secret_value() -> str:
    return f"sm-msft-{uuid.uuid4().hex}"


@pytest.fixture(scope="module")
def env_fallback_secret_value() -> str:
    return f"env-msft-{uuid.uuid4().hex}"


@pytest.fixture(scope="module")
def sm_store(sm_secret_value: str) -> Iterator[SecretStore]:
    secrets: Final[dict[str, str]] = {"MICROSOFT_CLIENT_SECRET": sm_secret_value}
    requested_ids: Final[list[str]] = []
    with wire_server(lambda req: _aws_secrets_manager_reply(secrets, requested_ids, req)) as wire:
        yield SecretStore(wire=wire, secrets=secrets, requested_ids=requested_ids)


@pytest.fixture(scope="module")
def entra_idp(sm_secret_value: str) -> Iterator[EntraIdp]:
    idp_box: list[EntraIdp] = []

    def handler(request: Request) -> Reply:
        return _entra_reply(idp_box[0], request)

    with wire_server(handler) as wire:
        idp: Final = EntraIdp(wire=wire, expected_secret=sm_secret_value)
        idp_box.append(idp)
        yield idp


@pytest.fixture(scope="module")
def sm_proxy(
    sm_store: SecretStore,
    entra_idp: EntraIdp,
    gateway_module: Gateway,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("msft-sso-sm")
    config: Final = _write_sm_config(directory, disable_password_login=True)
    with owned_proxy_process(
        gateway_module,
        directory,
        _base_entra_env(entra_idp.wire.url, sm_store.wire.url),
        config=config,
        remove_environment=("MICROSOFT_CLIENT_SECRET", "GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "PROXY_BASE_URL"),
        workers=2,
    ) as owned:
        yield owned


@pytest.fixture(scope="module")
def fallback_store() -> Iterator[SecretStore]:
    secrets: Final[dict[str, str]] = {}
    requested_ids: Final[list[str]] = []
    with wire_server(lambda req: _aws_secrets_manager_reply(secrets, requested_ids, req)) as wire:
        yield SecretStore(wire=wire, secrets=secrets, requested_ids=requested_ids)


@pytest.fixture(scope="module")
def missing_secret_proxy(
    fallback_store: SecretStore,
    entra_idp: EntraIdp,
    gateway_module: Gateway,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("msft-sso-missing-secret")
    config: Final = _write_sm_config(directory, disable_password_login=True)
    with owned_proxy_process(
        gateway_module,
        directory,
        _base_entra_env(entra_idp.wire.url, fallback_store.wire.url),
        config=config,
        remove_environment=("MICROSOFT_CLIENT_SECRET", "GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "PROXY_BASE_URL"),
        workers=2,
    ) as owned:
        yield owned


@pytest.fixture(scope="module")
def fallback_entra_idp(env_fallback_secret_value: str) -> Iterator[EntraIdp]:
    idp_box: list[EntraIdp] = []

    def handler(request: Request) -> Reply:
        return _entra_reply(idp_box[0], request)

    with wire_server(handler) as wire:
        idp: Final = EntraIdp(wire=wire, expected_secret=env_fallback_secret_value)
        idp_box.append(idp)
        yield idp


@pytest.fixture(scope="module")
def fallback_proxy(
    fallback_store: SecretStore,
    fallback_entra_idp: EntraIdp,
    env_fallback_secret_value: str,
    gateway_module: Gateway,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("msft-sso-sm-fallback")
    config: Final = _write_sm_config(directory, disable_password_login=False)
    env: Final = {
        **_base_entra_env(fallback_entra_idp.wire.url, fallback_store.wire.url),
        "MICROSOFT_CLIENT_SECRET": env_fallback_secret_value,
    }
    with owned_proxy_process(
        gateway_module,
        directory,
        env,
        config=config,
        remove_environment=("GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "PROXY_BASE_URL"),
        workers=2,
    ) as owned:
        yield owned


def test_microsoft_sso_reads_secret_from_aws_secret_manager_without_env(
    sm_proxy: OwnedProxy,
    sm_store: SecretStore,
    entra_idp: EntraIdp,
    sm_secret_value: str,
) -> None:
    sm_store.secrets["MICROSOFT_CLIENT_SECRET"] = sm_secret_value
    entra_idp.expected_secret = sm_secret_value

    readiness: Final = sm_proxy.gateway.request("GET", "/sso/readiness")
    assert readiness.status_code == 200, readiness.text
    readiness_body: Final = JSON_OBJECT.validate_json(readiness.content)
    assert readiness_body["status"] == "healthy", readiness.text
    assert readiness_body["provider"] == "microsoft", readiness.text
    assert sm_secret_value not in readiness.text

    callback: Final = _run_microsoft_login(sm_proxy.gateway, entra_idp.wire.url)
    assert callback.is_redirect, f"{callback.status_code} {callback.text}"
    token_cookie: Final = callback.cookies.get("token")
    assert token_cookie is not None, f"expected session token cookie, got {dict(callback.cookies)}"
    claims: Final = jwt.decode(token_cookie, options={"verify_signature": False})
    assert claims["user_email"] == "sm-user@example.com", claims
    assert sm_secret_value in entra_idp.seen_token_secrets
    assert "MICROSOFT_CLIENT_SECRET" in sm_store.requested_ids

    settings_resp: Final = sm_proxy.gateway.request("GET", "/get/sso_settings")
    assert settings_resp.status_code == 200, settings_resp.text
    assert sm_secret_value not in settings_resp.text
    settings_body: Final = JSON_OBJECT.validate_json(settings_resp.content)
    provenance: Final = settings_body["provenance"]
    assert isinstance(provenance, Mapping), settings_resp.text
    assert provenance["microsoft_client_secret"] == "unset", provenance

    proxy_logs: Final = sm_proxy.log.read_text(errors="replace")
    assert sm_secret_value not in proxy_logs


def test_microsoft_sso_password_login_gate_recognizes_secret_manager_secret(
    sm_proxy: OwnedProxy,
    sm_store: SecretStore,
    sm_secret_value: str,
) -> None:
    sm_store.secrets["MICROSOFT_CLIENT_SECRET"] = sm_secret_value
    response: Final = sm_proxy.gateway.client.post(
        "/login",
        data={"username": "admin", "password": sm_proxy.gateway.key},
    )
    assert response.status_code == 403, f"{response.status_code} {response.text}"


def test_microsoft_sso_reports_missing_when_absent_from_secret_manager_and_env(
    missing_secret_proxy: OwnedProxy,
) -> None:
    readiness: Final = missing_secret_proxy.gateway.request("GET", "/sso/readiness")
    assert readiness.status_code == 503, readiness.text
    detail: Final = JSON_OBJECT.validate_json(readiness.content)["detail"]
    assert isinstance(detail, Mapping), readiness.text
    assert detail["missing_environment_variables"] == ["MICROSOFT_CLIENT_SECRET"], readiness.text

    with httpx.Client(follow_redirects=False, trust_env=False, timeout=30) as browser:
        login: Final = browser.get(f"{_proxy_url(missing_secret_proxy.gateway)}/sso/key/generate")
    assert login.status_code == 500, f"{login.status_code} {login.text}"
    assert "MICROSOFT_CLIENT_SECRET" in login.text


def test_microsoft_sso_falls_back_to_process_env_when_secret_manager_misses(
    fallback_proxy: OwnedProxy,
    fallback_store: SecretStore,
    fallback_entra_idp: EntraIdp,
    env_fallback_secret_value: str,
) -> None:
    readiness: Final = fallback_proxy.gateway.request("GET", "/sso/readiness")
    assert readiness.status_code == 200, readiness.text
    assert env_fallback_secret_value not in readiness.text

    callback: Final = _run_microsoft_login(fallback_proxy.gateway, fallback_entra_idp.wire.url)
    assert callback.is_redirect, (
        f"{callback.status_code} {callback.text}\nlogs:\n{fallback_proxy.log.read_text(errors='replace')[-2000:]}"
    )
    assert callback.cookies.get("token") is not None
    assert env_fallback_secret_value in fallback_entra_idp.seen_token_secrets
    assert "MICROSOFT_CLIENT_SECRET" in fallback_store.requested_ids

    proxy_logs: Final = fallback_proxy.log.read_text(errors="replace")
    assert env_fallback_secret_value not in proxy_logs
