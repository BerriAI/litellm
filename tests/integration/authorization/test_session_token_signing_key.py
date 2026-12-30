import base64
import hashlib
import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import jwt
import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from integration._support.client import gateway_from_environment
from integration._support.process import OwnedProxy, owned_proxy_process

_PREFIX: Final = "litellm_login_"
_ADMIN: Final = "session-key-admin"


@dataclass(frozen=True, slots=True)
class _LoginProxy:
    owned: OwnedProxy
    master_key: str
    salt_key: str
    password: str


def _sealed_offline(key: str) -> str:
    """An admin login token sealed the way main seals one, under the SHA-256 of ``key``."""
    claims: Final = {
        "user_id": "forged-" + uuid.uuid4().hex,
        "user_role": "proxy_admin",
        "expires": "2999-01-01T00:00:00.000+00:00",
    }
    nonce: Final = os.urandom(12)
    sealed: Final = AESGCM(hashlib.sha256(key.encode()).digest()).encrypt(
        nonce, json.dumps(claims).encode(), _PREFIX.encode()
    )
    return _PREFIX + base64.urlsafe_b64encode(nonce + sealed).decode().rstrip("=")


@pytest.fixture(scope="module")
def login_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_LoginProxy]:
    salt_key: Final = "sk-salt-" + uuid.uuid4().hex
    password: Final = "pw-" + uuid.uuid4().hex
    overrides: Final = {
        "LITELLM_SALT_KEY": salt_key,
        "EXPERIMENTAL_UI_LOGIN": "true",
        "UI_USERNAME": _ADMIN,
        "UI_PASSWORD": password,
    }
    directory: Final[Path] = tmp_path_factory.mktemp("session-token-signing-key")
    with gateway_from_environment() as gateway, owned_proxy_process(gateway, directory, overrides, workers=2) as owned:
        yield _LoginProxy(owned, gateway.key, salt_key, password)


@pytest.mark.parametrize("sealed_with", ["salt key", "master key hash"])
def test_a_login_token_sealed_without_the_master_key_gets_401(login_proxy: _LoginProxy, sealed_with: str) -> None:
    key: Final = login_proxy.salt_key if sealed_with == "salt key" else login_proxy.master_key
    headers: Final = {"Authorization": f"Bearer {_sealed_offline(key)}"}
    client: Final = login_proxy.owned.gateway.client
    statuses: Final = (
        client.post("/key/generate", json={}, headers=headers).status_code,
        client.get("/key/info", headers=headers).status_code,
        client.get("/v1/models", headers=headers).status_code,
    )
    assert statuses == (401, 401, 401)


def _ui_login_token(login_proxy: _LoginProxy) -> str:
    login: Final = login_proxy.owned.gateway.client.post(
        "/v2/login", json={"username": _ADMIN, "password": login_proxy.password}
    )
    assert login.status_code == 200, login.text
    token: Final = jwt.decode(login.json()["token"], login_proxy.master_key, algorithms=["HS256"])["key"]
    assert token.startswith(_PREFIX)
    return token


def test_a_login_token_from_the_admin_ui_login_works(login_proxy: _LoginProxy) -> None:
    client: Final = login_proxy.owned.gateway.client
    headers: Final = {"Authorization": f"Bearer {_ui_login_token(login_proxy)}"}
    assert client.get("/v1/models", headers=headers).status_code == 200
    assert client.get("/user/info", headers=headers).status_code == 200


def test_a_login_token_gets_401_on_a_proxy_with_the_same_master_key_and_another_salt_key(
    login_proxy: _LoginProxy, tmp_path_factory: pytest.TempPathFactory
) -> None:
    headers: Final = {"Authorization": f"Bearer {_ui_login_token(login_proxy)}"}
    overrides: Final = {"LITELLM_SALT_KEY": "sk-salt-" + uuid.uuid4().hex, "EXPERIMENTAL_UI_LOGIN": "true"}
    directory: Final[Path] = tmp_path_factory.mktemp("session-token-other-salt-key")
    with gateway_from_environment() as gateway, owned_proxy_process(gateway, directory, overrides) as other:
        client: Final = other.gateway.client
        statuses: Final = (
            client.get("/v1/models", headers=headers).status_code,
            client.get("/user/info", headers=headers).status_code,
            client.post("/key/generate", json={}, headers=headers).status_code,
        )
    assert statuses == (401, 401, 401)
