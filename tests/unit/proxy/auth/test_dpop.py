import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException
from starlette.requests import Request

from litellm.llms.base_llm.auth.jwt_signing import rfc7638_thumbprint
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.auth.dpop import access_token_hash, open_dpop_proof
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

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
    ],
)
def test_a_server_behind_a_tls_ending_proxy_accepts_only_the_https_form_of_its_own_url(server_url, proof_url, accepted):
    opened = open_dpop_proof(dpop_proof(url=proof_url), method="POST", url=server_url, now=time.time())
    assert (opened is not None) is accepted


@pytest.mark.parametrize(
    "server_url, proof_url, accepted",
    [
        ("https://llm.example.com/v1/responses", "https://llm.example.com:443/v1/responses", True),
        ("https://llm.example.com:443/v1/responses", "https://llm.example.com/v1/responses", True),
        ("https://llm.example.com/v1/responses", "https://llm.example.com:/v1/responses", True),
        ("https://llm.example.com/v1/responses", "HTTPS://LLM.Example.COM/v1/responses", True),
        ("https://LLM.example.com/v1/responses", "https://llm.example.com/v1/responses", True),
        ("http://llm.example.com:80/v1/responses", "http://llm.example.com/v1/responses", True),
        ("http://llm.example.com:80/v1/responses", "https://llm.example.com/v1/responses", True),
        ("http://llm.example.com/v1/responses", "https://llm.example.com:443/v1/responses", True),
        ("https://[::1]/v1/responses", "https://[::1]:443/v1/responses", True),
        ("https://llm.example.com/v1/a~b", "https://llm.example.com/v1/a%7Eb", True),
        ("https://llm.example.com/v1/a%2Fb", "https://llm.example.com/v1/a%2fb", True),
        ("https://llm.example.com", "https://llm.example.com/", True),
        ("https://llm.example.com/v1/responses", "https://llm.example.com/V1/responses", False),
        ("https://llm.example.com/v1/a/b", "https://llm.example.com/v1/a%2Fb", False),
        ("https://llm.example.com/v1/responses", "http://llm.example.com:443/v1/responses", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com:80/v1/responses", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com:8443/v1/responses", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com./v1/responses", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com/v1/responses?x=1", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com/v1/responses#x", False),
        ("https://llm.example.com/v1/responses", "https://user@llm.example.com/v1/responses", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com:99999/v1/responses", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com:https/v1/responses", False),
        ("https://llm.example.com/v1/responses", "wss://llm.example.com/v1/responses", False),
        ("https://llm.example.com/v1/responses", "//llm.example.com/v1/responses", False),
        ("https://llm.example.com/v1/responses", "", False),
        ("https://llm.example.com/v1/responses", "https://llm.exam\tple.com/v1/responses", False),
        ("https://llm.example.com/v1/responses", " https://llm.example.com/v1/responses", False),
        ("https://llm.example.com/v1/responses", "https://llm.example.com/v1/responses\n", False),
        ("https://llm.example.com/v1/responses", 443, False),
    ],
)
def test_a_proof_names_this_server_under_any_spelling_of_the_same_uri(server_url, proof_url, accepted):
    opened = open_dpop_proof(dpop_proof(url=proof_url), method="POST", url=server_url, now=time.time())
    assert (opened is not None) is accepted


@pytest.mark.parametrize(
    "issued_at, accepted",
    [
        (1000, True),
        (1000.5, True),
        (940, True),
        (1060, True),
        (939.5, False),
        (1060.5, False),
        (True, False),
        (False, False),
        ("1000", False),
        (float("nan"), False),
        (float("inf"), False),
        (float("-inf"), False),
    ],
)
def test_a_proof_issued_at_any_numeric_date_inside_the_window_is_accepted(issued_at, accepted):
    opened = open_dpop_proof(dpop_proof(iat=issued_at), method="POST", url=URL, now=1000.0)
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
