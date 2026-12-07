"""RFC 9449 DPoP proof verification: a credential bound to a client's key is only usable together with
a fresh proof signed by that key, so a credential that leaks on its own is useless."""

import base64
import hashlib
import hmac
from typing import Final, NamedTuple

import jwt
from cryptography.hazmat.primitives.asymmetric import ec
from pydantic import TypeAdapter

from litellm.llms.base_llm.auth.jwt_signing import rfc7638_thumbprint

DPOP_ALGORITHM: Final = "ES256"
DPOP_PROOF_WINDOW_SECONDS: Final = 60
DPOP_JKT_METADATA_KEY: Final = "dpop_jkt"
"""Where a key-bound credential names its key: the credential's own metadata, a field every copy and
cache of the credential already carries, so the binding cannot be dropped along the way."""
_JWK: Final = TypeAdapter(dict[str, object])


class DpopProof(NamedTuple):
    jkt: str
    jti: str


def access_token_hash(access_token: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(access_token.encode("ascii")).digest()).rstrip(b"=").decode("ascii")


def _names_endpoint(htu: object, url: str) -> bool:
    """Whether a proof's ``htu`` names this server's ``url``. A server behind a proxy that ends TLS sees its
    own URL as http on the same host and path, so the https form of that URL is this endpoint too. A proof
    made for http never satisfies a server that sees https."""
    return htu == url or (url.startswith("http://") and htu == "https://" + url.removeprefix("http://"))


def open_dpop_proof(
    proof: str | None, *, method: str, url: str, now: float, access_token: str | None = None
) -> DpopProof | None:
    """The key thumbprint and ``jti`` of a proof that is signed by the public key it carries, names this
    request's method and URL, was made within the acceptance window and, when presented with an access
    token, names that token. ``None`` for anything else; the caller owns the replay check on ``jti``."""
    if not proof:
        return None
    try:
        header: Final = jwt.get_unverified_header(proof)
        jwk: Final = _JWK.validate_python(header.get("jwk"))
        if header.get("typ") != "dpop+jwt" or "d" in jwk:
            return None
        key: Final[object] = jwt.PyJWK(jwk, algorithm=DPOP_ALGORITHM).key
        if not isinstance(key, ec.EllipticCurvePublicKey):
            return None
        claims: Final = jwt.decode(
            proof,
            key,
            algorithms=(DPOP_ALGORITHM,),
            options={"require": ["jti", "htm", "htu", "iat"], "verify_iat": False},
        )
    except (jwt.PyJWTError, ValueError, TypeError, UnicodeError):
        return None
    issued_at: Final[object] = claims["iat"]
    jti: Final[object] = claims["jti"]
    if not isinstance(issued_at, int) or abs(now - issued_at) > DPOP_PROOF_WINDOW_SECONDS:
        return None
    if not isinstance(jti, str) or not jti:
        return None
    if claims["htm"] != method or not _names_endpoint(claims["htu"], url):
        return None
    if access_token is not None:
        ath: Final[object] = claims.get("ath")
        try:
            expected_ath = access_token_hash(access_token)
        except UnicodeEncodeError:
            return None
        if not isinstance(ath, str) or not hmac.compare_digest(ath, expected_ath):
            return None
    return DpopProof(jkt=rfc7638_thumbprint(key), jti=jti)
