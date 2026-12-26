"""RFC 9449 DPoP proof verification: a credential bound to a client's key is only usable together with
a fresh proof signed by that key, so a credential that leaks on its own is useless."""

import base64
import hashlib
import math
import re
from typing import Final, NamedTuple
from urllib.parse import urlsplit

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
_DEFAULT_PORTS: Final = {"http": 80, "https": 443}
_PERCENT_ENCODED: Final = re.compile(r"%[0-9A-Fa-f]{2}")
_UNRESERVED: Final = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


class DpopProof(NamedTuple):
    jkt: str
    jti: str


def access_token_hash(access_token: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(access_token.encode("ascii")).digest()).rstrip(b"=").decode("ascii")


def _normalized_percent_encoding(match: re.Match[str]) -> str:
    decoded: Final = chr(int(match.group()[1:], 16))
    return decoded if decoded in _UNRESERVED else match.group().upper()


def _normalized_uri(uri: str) -> str | None:
    """``uri`` after RFC 3986 syntax- and scheme-based normalization, as RFC 9449 section 4.3 asks of
    ``htu``. ``None`` for anything that is not an absolute http or https URI with a host and no userinfo,
    query, or fragment."""
    try:
        parts: Final = urlsplit(uri)
        port: Final = parts.port
    except ValueError:
        return None
    scheme: Final = parts.scheme.lower()
    host: Final = parts.hostname
    if scheme not in _DEFAULT_PORTS or not host or "@" in parts.netloc:
        return None
    if any(character in "?#" or character.isspace() or not character.isprintable() for character in uri):
        return None
    authority: Final = f"[{host}]" if ":" in host else host
    port_suffix: Final = "" if port is None or port == _DEFAULT_PORTS[scheme] else f":{port}"
    path: Final = _PERCENT_ENCODED.sub(_normalized_percent_encoding, parts.path) or "/"
    return f"{scheme}://{authority}{port_suffix}{path}"


def _numeric_date(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _names_endpoint(htu: object, url: str) -> bool:
    """Whether a proof's ``htu`` names this server's ``url``. A server behind a proxy that ends TLS sees its
    own URL as http on the same host and path, so the https form of that URL is this endpoint too. A proof
    made for http never satisfies a server that sees https."""
    if not isinstance(htu, str):
        return False
    proof_uri: Final = _normalized_uri(htu)
    server_uri: Final = _normalized_uri(url)
    if proof_uri is None or server_uri is None:
        return False
    return proof_uri == server_uri or (
        server_uri.startswith("http://")
        and proof_uri == _normalized_uri("https://" + server_uri.removeprefix("http://"))
    )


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
    issued_at: Final = _numeric_date(claims["iat"])
    jti: Final[object] = claims["jti"]
    if issued_at is None or abs(now - issued_at) > DPOP_PROOF_WINDOW_SECONDS:
        return None
    if not isinstance(jti, str) or not jti:
        return None
    if claims["htm"] != method or not _names_endpoint(claims["htu"], url):
        return None
    if access_token is not None and claims.get("ath") != access_token_hash(access_token):
        return None
    return DpopProof(jkt=rfc7638_thumbprint(key), jti=jti)
