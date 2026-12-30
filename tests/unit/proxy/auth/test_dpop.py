import asyncio
import json
import secrets
import time
from typing import Final, NoReturn

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException
from starlette.requests import Request
from starlette.types import Message
from starlette.websockets import WebSocket

from litellm.llms.base_llm.auth.jwt_signing import rfc7638_thumbprint
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.auth.dpop import DPOP_JKT_METADATA_KEY, access_token_hash, open_dpop_proof
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth, user_api_key_auth_websocket_for_model
from litellm.proxy.common_utils.realtime_utils import mark_native_websocket_connection
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.proxy_server import hash_token
from litellm.redis.stores.auth_cache import AuthObject
from tests.unit.proxy._prisma import prisma_with_empty_config

URL = "https://llm.example.com/v1/chat/completions"
KEY = ec.generate_private_key(ec.SECP256R1())
OTHER_KEY = ec.generate_private_key(ec.SECP256R1())


def dpop_proof(key=KEY, *, method="POST", url=URL, access_token=None, header=None, **claims):
    jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(key.public_key()))
    payload = {"jti": f"jti-{time.time_ns()}", "htm": method, "htu": url, "iat": int(time.time()), **claims}
    if access_token is not None:
        payload["ath"] = access_token_hash(access_token)
    return jwt.encode(payload, key, algorithm="ES256", headers={"typ": "dpop+jwt", "jwk": jwk, **(header or {})})


def _open(proof, access_token=None):
    return open_dpop_proof(proof, method="POST", url=URL, now=time.time(), access_token=access_token)


def test_a_valid_proof_answers_the_thumbprint_of_the_key_that_signed_it():
    opened = _open(dpop_proof(jti="one", access_token="tok"), access_token="tok")
    assert opened is not None
    assert (opened.jkt, opened.jti) == (rfc7638_thumbprint(KEY.public_key()), "one")
    assert _open(dpop_proof(OTHER_KEY)).jkt == rfc7638_thumbprint(OTHER_KEY.public_key())


@pytest.mark.parametrize(
    "server_url, proof_url, accepted",
    [
        ("http://llm.example.com/v1/responses", "https://llm.example.com/v1/responses", True),
        ("http://llm.example.com:8443/v1/responses", "https://llm.example.com:8443/v1/responses", True),
        ("https://llm.example.com/v1/responses", "http://llm.example.com/v1/responses", False),
        ("http://llm.example.com/v1/responses", "https://other.example.com/v1/responses", False),
        ("http://llm.example.com/v1/responses", "https://llm.example.com/v1/models", False),
        ("http://llm.example.com/v1/responses", "https://llm.example.com:8443/v1/responses", False),
        ("http://llm.example.com/v1/responses", "ws://llm.example.com/v1/responses", False),
    ],
)
def test_a_server_behind_a_tls_ending_proxy_accepts_only_the_https_form_of_its_own_url(server_url, proof_url, accepted):
    opened = open_dpop_proof(dpop_proof(url=proof_url), method="POST", url=server_url, now=time.time())
    assert (opened is not None) is accepted


def _signed_by_another_key():
    header, payload, _ = dpop_proof().split(".")
    return ".".join((header, payload, dpop_proof(OTHER_KEY).split(".")[2]))


@pytest.mark.parametrize(
    "proof, access_token",
    [
        (None, None),
        ("not-a-jwt", None),
        (dpop_proof(method="GET"), None),
        (dpop_proof(url="https://llm.example.com/v1/models"), None),
        (dpop_proof(iat=int(time.time()) - 600), None),
        (dpop_proof(iat=int(time.time()) + 600), None),
        (dpop_proof(iat="now"), None),
        (dpop_proof(jti=""), None),
        (dpop_proof(header={"typ": "JWT"}), None),
        (dpop_proof(header={"jwk": {"kty": "oct", "k": "c2VjcmV0"}}), None),
        (dpop_proof(header={"jwk": json.loads(jwt.algorithms.ECAlgorithm.to_jwk(KEY))}), None),
        (_signed_by_another_key(), None),
        (dpop_proof(), "tok"),
        (dpop_proof(access_token="another-token"), "tok"),
    ],
    ids=[
        "missing",
        "garbage",
        "another method",
        "another url",
        "stale",
        "from the future",
        "iat not a number",
        "empty jti",
        "wrong typ",
        "symmetric key",
        "private key in header",
        "signature from another key",
        "no token hash",
        "hash of another token",
    ],
)
def test_anything_but_a_fresh_proof_for_this_request_and_token_is_refused(proof, access_token):
    assert _open(proof, access_token) is None


def _request(headers):
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"host", b"llm.example.com"), *((k.encode(), v.encode()) for k, v in headers.items())],
        }
    )


async def _authenticate(monkeypatch, credential, scheme, proof):
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-master")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    authorization = f"{scheme} {credential}"
    headers = {"authorization": authorization, **({"dpop": proof} if proof else {})}
    return await user_api_key_auth(request=_request(headers), api_key=authorization)


@pytest.fixture
def bound_credential(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-dpop-test")
    admin = LiteLLM_UserTable(user_id="moyai-admin", user_role=LitellmUserRoles.PROXY_ADMIN.value, models=[])
    return ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        admin, team_id="team-a", dpop_jkt=rfc7638_thumbprint(KEY.public_key())
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["DPoP", "Bearer"])
async def test_a_key_bound_credential_authenticates_only_with_a_proof_from_its_key(
    monkeypatch, bound_credential, scheme
):
    """The proof is demanded where every authenticated request converges, for an admin too, and under
    either scheme, so a bound credential can never be downgraded to a plain bearer token."""
    for proof in (None, dpop_proof(OTHER_KEY, access_token=bound_credential), dpop_proof()):
        with pytest.raises(HTTPException) as refused:
            await _authenticate(monkeypatch, bound_credential, scheme, proof)
        assert refused.value.status_code == 401
        assert refused.value.headers == {"WWW-Authenticate": 'DPoP error="invalid_dpop_proof", algs="ES256"'}
    proof = dpop_proof(access_token=bound_credential)
    assert (await _authenticate(monkeypatch, bound_credential, scheme, proof)).user_id == "moyai-admin"
    with pytest.raises(HTTPException) as replayed:
        await _authenticate(monkeypatch, bound_credential, scheme, proof)
    assert replayed.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "fixed_model", "websocket_scheme", "proof_scheme", "accepted"),
    [
        ("/soniox", True, "ws", "http", True),
        ("/soniox", True, "ws", "ws", True),
        ("/soniox", True, "ws", "wss", True),
        ("/soniox", True, "wss", "https", True),
        ("/soniox", True, "wss", "wss", True),
        ("/soniox", True, "wss", "http", False),
        ("/soniox", True, "wss", "ws", False),
        ("/v1/realtime", False, "ws", "http", False),
        ("/v1/realtime", False, "ws", "ws", True),
        ("/v1/realtime", False, "ws", "wss", False),
        ("/v1/realtime", False, "wss", "https", False),
        ("/v1/realtime", False, "wss", "wss", True),
        ("/v1/realtime", False, "wss", "http", False),
        ("/v1/realtime", False, "wss", "ws", False),
    ],
)
async def test_only_the_native_websocket_accepts_dpop_proofs_for_its_http_or_ws_url(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    fixed_model: bool,
    websocket_scheme: str,
    proof_scheme: str,
    accepted: bool,
) -> None:
    credential: Final = f"sk-{secrets.token_hex(16)}"
    token: Final = hash_token(credential)
    key_cache: Final = UserApiKeyCache()
    key_cache.set_cache(
        key=AuthObject.virtual_key(token),
        value=UserAPIKeyAuth(
            token=token,
            models=["soniox-rt"],
            metadata={DPOP_JKT_METADATA_KEY: rfc7638_thumbprint(KEY.public_key())},
        ),
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", secrets.token_hex(16))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", key_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    proof: Final = dpop_proof(method="GET", url=f"{proof_scheme}://llm.example.com{path}", access_token=credential)

    async def receive() -> NoReturn:
        pytest.fail("Authentication read a WebSocket frame")

    async def send(message: Message) -> NoReturn:
        pytest.fail(f"Authentication sent a WebSocket frame: {message}")

    websocket: Final = WebSocket(
        {
            "type": "websocket",
            "scheme": websocket_scheme,
            "path": path,
            "query_string": b"",
            "headers": [
                (b"host", b"llm.example.com"),
                (b"authorization", f"Bearer {credential}".encode()),
                (b"dpop", proof.encode()),
            ],
        },
        receive=receive,
        send=send,
    )

    async def authenticate_on_its_own_connection() -> UserAPIKeyAuth:
        if fixed_model:
            mark_native_websocket_connection()
        return await user_api_key_auth_websocket_for_model(
            websocket, "soniox-rt", fixed_model=fixed_model, close_on_auth_error=False
        )

    if not accepted:
        with pytest.raises(HTTPException) as rejected:
            await asyncio.create_task(authenticate_on_its_own_connection())
        assert rejected.value.status_code == 401
        return
    authorized: Final = await asyncio.create_task(authenticate_on_its_own_connection())
    assert authorized.api_key == token
