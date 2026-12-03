import json
from typing import Final

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from litellm.proxy.auth.connected_app_proofs import InvalidProof, sha256_b64, verify_client_assertion, verify_dpop

_PRIVATE_KEY = ec.derive_private_key(1, ec.SECP256R1())
_PUBLIC_KEY: Final = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(_PRIVATE_KEY.public_key()))
_JKT: Final = sha256_b64(json.dumps(_PUBLIC_KEY, separators=(",", ":"), sort_keys=True).encode())
_NOW: Final = 1800000000
_TOKEN: Final = "llmca_at_" + "A" * 43
_URL: Final = "https://gateway.example/v1/models"
_CLAIMS: Final = {"htm": "GET", "htu": _URL, "iat": _NOW, "jti": "proof-1", "ath": sha256_b64(_TOKEN.encode())}


def _proof(claims: dict[str, object], key: ec.EllipticCurvePrivateKey = _PRIVATE_KEY) -> str:
    return jwt.encode(claims, key, algorithm="ES256", headers={"typ": "dpop+jwt", "jwk": _PUBLIC_KEY})


def _verify(proof: str, now: int = _NOW):
    return verify_dpop(proof, enrolled_jkt=_JKT, method="GET", external_uri=_URL, primary_now=now, access_token=_TOKEN)


def test_signed_dpop_has_a_bounded_replay_window() -> None:
    evidence = _verify(_proof(_CLAIMS))
    assert (evidence.kind, evidence.namespace, evidence.valid_from, evidence.retain_until) == (
        "dpop",
        _JKT,
        _NOW - 60,
        _NOW + 90,
    )
    evidence.check_time(_NOW + 60)
    with pytest.raises(InvalidProof, match="window"):
        evidence.check_time(_NOW + 61)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"htu": _URL + "?ignored=1"}, id="external-target"),
        pytest.param({"htm": "POST"}, id="method"),
        pytest.param({"ath": "wrong"}, id="token-binding"),
        pytest.param({"iat": True}, id="boolean-timestamp"),
        pytest.param({"iat": _NOW + 61}, id="future-proof"),
        pytest.param({"jti": ""}, id="empty-jti"),
    ],
)
def test_dpop_rejects_wrong_binding(changes: dict[str, object]) -> None:
    with pytest.raises(InvalidProof):
        _verify(_proof({**_CLAIMS, **changes}))


def test_dpop_cannot_use_a_different_signer_than_its_embedded_key() -> None:
    with pytest.raises(InvalidProof, match="signature"):
        _verify(_proof(_CLAIMS, ec.derive_private_key(2, ec.SECP256R1())))


_ISSUER: Final = "https://gateway.example/mounted"


@pytest.mark.parametrize(
    ("audience", "accepted"),
    [
        (_ISSUER, True),
        ([_ISSUER], True),
        (_ISSUER + "/token", False),
        (_ISSUER + "/revoke", False),
        (_ISSUER + "/connected_apps/pairing/verify", False),
        (_ISSUER + "/", False),
        ([_ISSUER, _ISSUER], False),
        ([_ISSUER, _ISSUER + "/token"], False),
        ([], False),
    ],
)
@pytest.mark.parametrize("typ", ["client-authentication+jwt", "JWT", None])
def test_client_assertion_binds_audience_and_uses_the_client_replay_namespace(
    audience: str | list[str], accepted: bool, typ: str | None
) -> None:
    client = "llmca_client_" + "A" * 43
    assertion = jwt.encode(
        {"iss": client, "sub": client, "aud": audience, "iat": _NOW, "exp": _NOW + 60, "jti": "assertion-1"},
        _PRIVATE_KEY,
        algorithm="ES256",
        headers={"kid": _JKT, "typ": typ},
    )
    options = {"client_id": client, "enrolled_keys": {_JKT: _PUBLIC_KEY}, "issuer": _ISSUER, "primary_now": _NOW}
    if not accepted:
        with pytest.raises(InvalidProof, match="audience"):
            verify_client_assertion(assertion, **options)
    else:
        evidence = verify_client_assertion(assertion, **options)
        assert (evidence.kind, evidence.namespace, evidence.retain_until) == ("client_assertion", client, _NOW + 90)
        with pytest.raises(InvalidProof, match="window"):
            evidence.check_time(_NOW + 60)
