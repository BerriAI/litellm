from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from tests.integration._support.client import gateway_from_environment
from tests.integration._support.process import OwnedProxy, owned_proxy_process

SESSION_TOKEN_PREFIX: Final = "litellm_login_"
ADMIN_USERNAME: Final = "session-key-admin"


@dataclass(frozen=True, slots=True)
class _SessionKeyProxy:
    owned: OwnedProxy
    master_key: str
    salt_key: str
    admin_password: str


def _seal_token_offline(payload: dict[str, object], key: str) -> str:
    derived: Final = hashlib.sha256(key.encode("utf-8")).digest()
    nonce: Final = os.urandom(12)
    ciphertext: Final = AESGCM(derived).encrypt(
        nonce, json.dumps(payload).encode("utf-8"), SESSION_TOKEN_PREFIX.encode("utf-8")
    )
    return SESSION_TOKEN_PREFIX + base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii").rstrip("=")


def _open_token_offline(token: str, key: str, *, domain: bytes | None = None) -> str | None:
    if not token.startswith(SESSION_TOKEN_PREFIX):
        return None
    encoded: Final = token.removeprefix(SESSION_TOKEN_PREFIX)
    sealed: Final = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
    derived: Final = (
        hmac.new(domain, key.encode("utf-8"), hashlib.sha256).digest()
        if domain is not None
        else hashlib.sha256(key.encode("utf-8")).digest()
    )
    try:
        return AESGCM(derived).decrypt(sealed[:12], sealed[12:], SESSION_TOKEN_PREFIX.encode("utf-8")).decode("utf-8")
    except Exception:
        return None


@pytest.fixture(scope="module")
def session_key_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_SessionKeyProxy]:
    salt_key: Final = "salt-" + uuid.uuid4().hex
    admin_password: Final = "pw-" + uuid.uuid4().hex
    overrides: Final = {
        "LITELLM_SALT_KEY": salt_key,
        "EXPERIMENTAL_UI_LOGIN": "true",
        "UI_USERNAME": ADMIN_USERNAME,
        "UI_PASSWORD": admin_password,
    }
    directory: Final = tmp_path_factory.mktemp("session-token-signing-key")
    with gateway_from_environment() as rig, owned_proxy_process(rig, directory, overrides, workers=2) as owned:
        yield _SessionKeyProxy(
            owned=owned,
            master_key=rig.key,
            salt_key=salt_key,
            admin_password=admin_password,
        )


def test_salt_key_forged_session_token_is_rejected_on_admin_and_llm_routes(
    session_key_proxy: _SessionKeyProxy,
) -> None:
    assert session_key_proxy.salt_key != session_key_proxy.master_key
    forged_payload: Final[dict[str, object]] = {
        "user_id": "forged-admin-" + uuid.uuid4().hex,
        "user_role": "proxy_admin",
        "expires": "2099-01-01T00:00:00.000+00:00",
    }
    client: Final[httpx.Client] = session_key_proxy.owned.gateway.client
    for forged in (
        _seal_token_offline(forged_payload, session_key_proxy.salt_key),
        _seal_token_offline(forged_payload, session_key_proxy.master_key),
    ):
        headers: Final = {"Authorization": f"Bearer {forged}"}

        key_gen: Final = client.post("/key/generate", json={"max_budget": 100}, headers=headers)
        assert key_gen.status_code == 401, key_gen.text

        key_info: Final = client.get("/key/info", headers=headers)
        assert key_info.status_code == 401, key_info.text

        models: Final = client.get("/v1/models", headers=headers)
        assert models.status_code == 401, models.text


def test_experimental_ui_login_mints_master_key_sealed_token_that_authenticates(
    session_key_proxy: _SessionKeyProxy,
) -> None:
    client: Final[httpx.Client] = session_key_proxy.owned.gateway.client
    login: Final = client.post(
        "/v2/login",
        json={"username": ADMIN_USERNAME, "password": session_key_proxy.admin_password},
    )
    assert login.status_code == 200, login.text
    jwt_token: Final = login.json().get("token")
    assert isinstance(jwt_token, str), login.text
    claims: Final = jwt.decode(jwt_token, session_key_proxy.master_key, algorithms=["HS256"])
    token: Final = claims.get("key")
    assert isinstance(token, str) and token.startswith(SESSION_TOKEN_PREFIX), claims

    assert _open_token_offline(token, session_key_proxy.salt_key) is None
    assert _open_token_offline(token, session_key_proxy.master_key) is None
    assert _open_token_offline(token, session_key_proxy.master_key, domain=b"litellm-session-token:v1") is not None

    headers: Final = {"Authorization": f"Bearer {token}"}
    models: Final = client.get("/v1/models", headers=headers)
    assert models.status_code == 200, models.text

    user_info: Final = client.get("/user/info", headers=headers)
    assert user_info.status_code == 200, user_info.text
