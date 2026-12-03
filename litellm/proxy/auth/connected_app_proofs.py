import base64
import hashlib
import hmac
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import jwt
from cryptography.hazmat.primitives.asymmetric import ec

from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import is_str_keyed_dict
from litellm.llms.base_llm.auth.jwt_signing import rfc7638_thumbprint

_SEGMENT: Final = re.compile(r"[A-Za-z0-9_-]+", re.ASCII)
_WINDOW: Final = 60
_MARGIN: Final = 30
_MAX_JWT_BYTES: Final = 8192


class InvalidProof(ValueError):
    pass


@dataclass(frozen=True)
class ReplayEvidence:
    kind: Literal["dpop", "client_assertion"]
    namespace: str
    digest: bytes
    valid_from: int
    valid_until: int
    inclusive_deadline: bool = False

    @property
    def retain_until(self) -> int:
        return self.valid_until + _MARGIN

    def check_time(self, primary_now: int) -> None:
        if primary_now < self.valid_from or primary_now >= self.valid_until + int(self.inclusive_deadline):
            raise InvalidProof("Proof is outside its acceptance window")


def sha256_b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(value).digest()).decode("ascii").rstrip("=")


def _reject_duplicate_members(entries: Sequence[tuple[str, object]]) -> Mapping[str, object]:
    result: Final = dict(entries)
    if len(result) != len(entries):
        raise InvalidProof("Duplicate JWT member")
    return result


def _jwt_objects(token: str) -> tuple[Mapping[str, object], Mapping[str, object]]:
    if len(token) > _MAX_JWT_BYTES:
        raise InvalidProof("JWT is too large")
    segments: Final = token.split(".")
    if len(segments) != 3:
        raise InvalidProof("Expected a compact JWS")
    decoded: Final = tuple(map(_decode_segment, segments))
    try:
        header: Final[object] = json.loads(decoded[0].decode("utf-8"), object_pairs_hook=_reject_duplicate_members)
        claims: Final[object] = json.loads(decoded[1].decode("utf-8"), object_pairs_hook=_reject_duplicate_members)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise InvalidProof("Invalid JWT JSON") from exc
    if not is_str_keyed_dict(header) or not is_str_keyed_dict(claims):
        raise InvalidProof("Expected JWT objects")
    return header, claims


def _decode_segment(segment: str) -> bytes:
    if not _SEGMENT.fullmatch(segment):
        raise InvalidProof("Invalid JWS segment")
    try:
        octets: Final = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
    except ValueError as exc:
        raise InvalidProof("Invalid JWS encoding") from exc
    if base64.urlsafe_b64encode(octets).decode("ascii").rstrip("=") != segment:
        raise InvalidProof("Noncanonical JWS encoding")
    return octets


def _verify_signature(token: str, key: ec.EllipticCurvePublicKey) -> None:
    try:
        jwt.decode(
            token,
            key,
            algorithms=["ES256"],
            options={
                "verify_aud": False,
                "verify_exp": False,
                "verify_iat": False,
                "verify_nbf": False,
                "verify_iss": False,
                "verify_sub": False,
                "verify_jti": False,
            },
        )
    except (jwt.PyJWTError, ValueError, TypeError) as exc:
        raise InvalidProof("Invalid ES256 signature") from exc


def _public_jwk(value: object) -> ec.EllipticCurvePublicKey:
    if not is_str_keyed_dict(value) or value.keys() != {"kty", "crv", "x", "y"}:
        raise InvalidProof("Expected a public P-256 JWK")
    x, y = value["x"], value["y"]
    if (value["kty"], value["crv"]) != ("EC", "P-256") or not isinstance(x, str) or not isinstance(y, str):
        raise InvalidProof("Invalid public P-256 JWK")
    if any(not _canonical_coordinate(coord) for coord in (x, y)):
        raise InvalidProof("Invalid public P-256 JWK")
    try:
        key: Final[object] = jwt.PyJWK.from_dict(dict(value), algorithm="ES256").key
    except (jwt.PyJWTError, ValueError, TypeError) as exc:
        raise InvalidProof("Invalid public P-256 JWK") from exc
    if not isinstance(key, ec.EllipticCurvePublicKey):
        raise InvalidProof("Invalid public P-256 JWK")
    return key


def _canonical_coordinate(value: str) -> bool:
    return len(value) == 43 and _SEGMENT.fullmatch(value) is not None and value[-1] in "AEIMQUYcgkosw048"


def _jti_digest(claims: Mapping[str, object]) -> bytes:
    value: Final = claims.get("jti")
    if not isinstance(value, str) or not value or len(value) > 512:
        raise InvalidProof("Invalid JTI")
    try:
        return hashlib.sha256(value.encode("utf-8")).digest()
    except UnicodeError as exc:
        raise InvalidProof("Invalid JTI") from exc


def verify_dpop(
    token: str,
    *,
    enrolled_jkt: str,
    method: str,
    external_uri: str,
    primary_now: int,
    access_token: str | None = None,
) -> ReplayEvidence:
    header, claims = _jwt_objects(token)
    if set(header) != {"alg", "typ", "jwk"} or header["alg"] != "ES256" or header["typ"] != "dpop+jwt":
        raise InvalidProof("Invalid DPoP header")
    key: Final = _public_jwk(header["jwk"])
    jkt: Final = rfc7638_thumbprint(key)
    if not hmac.compare_digest(jkt, enrolled_jkt):
        raise InvalidProof("DPoP key is not enrolled")
    _verify_signature(token, key)
    if claims.get("htm") != method or claims.get("htu") != external_uri:
        raise InvalidProof("DPoP target does not match")
    ath: Final = claims.get("ath")
    if access_token is None:
        if "ath" in claims:
            raise InvalidProof("Unexpected access-token hash")
    elif (
        not isinstance(ath, str)
        or not ath.isascii()
        or not hmac.compare_digest(ath, sha256_b64(access_token.encode("ascii")))
    ):
        raise InvalidProof("DPoP access-token hash does not match")
    iat: Final = claims.get("iat")
    if type(iat) is not int:
        raise InvalidProof("Invalid DPoP issuance time")
    proof: Final = ReplayEvidence(
        "dpop", jkt, _jti_digest(claims), iat - _WINDOW, iat + _WINDOW, inclusive_deadline=True
    )
    proof.check_time(primary_now)
    return proof


def verify_client_assertion(
    token: str,
    *,
    client_id: str,
    enrolled_keys: Mapping[str, Mapping[str, str]],
    issuer: str,
    primary_now: int,
) -> ReplayEvidence:
    header, claims = _jwt_objects(token)
    if set(header) - {"alg", "typ", "kid"} or header.get("alg") != "ES256":
        raise InvalidProof("Invalid assertion header")
    kid: Final = header.get("kid")
    if "kid" in header and (not isinstance(kid, str) or kid not in enrolled_keys):
        raise InvalidProof("Client assertion key is not enrolled")
    keys: Final = (enrolled_keys[kid],) if isinstance(kid, str) else tuple(enrolled_keys.values())
    for jwk in keys:
        try:
            _verify_signature(token, _public_jwk(jwk))
            break
        except InvalidProof:
            continue
    else:
        raise InvalidProof("Client assertion is not signed by an enrolled key")
    audience: Final = claims.get("aud")
    if (claims.get("iss"), claims.get("sub")) != (client_id, client_id) or audience not in (issuer, [issuer]):
        raise InvalidProof("Client assertion identity or audience does not match")
    if "nbf" in claims:
        raise InvalidProof("Unexpected client assertion start time")
    iat, exp = claims.get("iat"), claims.get("exp")
    if type(iat) is not int or type(exp) is not int or not 0 < exp - iat <= _WINDOW:
        raise InvalidProof("Invalid client assertion lifetime")
    assertion: Final = ReplayEvidence("client_assertion", client_id, _jti_digest(claims), iat, exp)
    assertion.check_time(primary_now)
    return assertion
