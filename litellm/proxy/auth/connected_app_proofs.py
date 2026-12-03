import base64
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Final, Literal

import jwt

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
        if (
            primary_now < self.valid_from
            or primary_now > self.valid_until
            or (primary_now == self.valid_until and not self.inclusive_deadline)
        ):
            raise InvalidProof("Proof is outside its acceptance window")


def sha256_b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(value).digest()).decode("ascii").rstrip("=")


def _reject_duplicate_members(entries: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(entries)
    if len(result) != len(entries):
        raise InvalidProof("Duplicate JWT member")
    return result


def _jwt_objects(token: str) -> tuple[dict[str, object], dict[str, object]]:
    if len(token) > _MAX_JWT_BYTES:
        raise InvalidProof("JWT is too large")
    segments = token.split(".")
    if len(segments) != 3:
        raise InvalidProof("Expected a compact JWS")
    decoded: list[bytes] = []
    for segment in segments:
        if not _SEGMENT.fullmatch(segment):
            raise InvalidProof("Invalid JWS segment")
        try:
            octets = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
        except ValueError as exc:
            raise InvalidProof("Invalid JWS encoding") from exc
        if base64.urlsafe_b64encode(octets).decode("ascii").rstrip("=") != segment:
            raise InvalidProof("Noncanonical JWS encoding")
        decoded.append(octets)
    try:
        header: object = json.loads(decoded[0].decode("utf-8"), object_pairs_hook=_reject_duplicate_members)
        claims: object = json.loads(decoded[1].decode("utf-8"), object_pairs_hook=_reject_duplicate_members)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise InvalidProof("Invalid JWT JSON") from exc
    if not isinstance(header, dict) or not isinstance(claims, dict):
        raise InvalidProof("Expected JWT objects")
    return header, claims


def _verify_signature(token: str, jwk: dict[str, str]) -> None:
    try:
        jwt.decode(
            token,
            jwt.PyJWK.from_dict(jwk, algorithm="ES256"),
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


def _public_jwk(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != {"kty", "crv", "x", "y"}:
        raise InvalidProof("Expected a public P-256 JWK")
    x, y = value["x"], value["y"]
    if (
        value["kty"] != "EC"
        or value["crv"] != "P-256"
        or not isinstance(x, str)
        or not isinstance(y, str)
        or any(
            len(coord) != 43 or not _SEGMENT.fullmatch(coord) or coord[-1] not in "AEIMQUYcgkosw048" for coord in (x, y)
        )
    ):
        raise InvalidProof("Invalid public P-256 JWK")
    return {"kty": "EC", "crv": "P-256", "x": x, "y": y}


def _jti_digest(claims: dict[str, object]) -> bytes:
    value = claims.get("jti")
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
    jwk = _public_jwk(header["jwk"])
    jkt = sha256_b64(json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode("ascii"))
    if not hmac.compare_digest(jkt, enrolled_jkt):
        raise InvalidProof("DPoP key is not enrolled")
    _verify_signature(token, jwk)
    if claims.get("htm") != method or claims.get("htu") != external_uri:
        raise InvalidProof("DPoP target does not match")
    ath = claims.get("ath")
    if access_token is None:
        if "ath" in claims:
            raise InvalidProof("Unexpected access-token hash")
    elif (
        not isinstance(ath, str)
        or not ath.isascii()
        or not hmac.compare_digest(ath, sha256_b64(access_token.encode("ascii")))
    ):
        raise InvalidProof("DPoP access-token hash does not match")
    iat = claims.get("iat")
    if type(iat) is not int:
        raise InvalidProof("Invalid DPoP issuance time")
    proof = ReplayEvidence("dpop", jkt, _jti_digest(claims), iat - _WINDOW, iat + _WINDOW, inclusive_deadline=True)
    proof.check_time(primary_now)
    return proof


def verify_client_assertion(
    token: str,
    *,
    client_id: str,
    enrolled_keys: dict[str, dict[str, str]],
    issuer: str,
    primary_now: int,
) -> ReplayEvidence:
    header, claims = _jwt_objects(token)
    if set(header) - {"alg", "typ", "kid"} or header.get("alg") != "ES256":
        raise InvalidProof("Invalid assertion header")
    kid = header.get("kid")
    if "kid" in header:
        if not isinstance(kid, str) or kid not in enrolled_keys:
            raise InvalidProof("Client assertion key is not enrolled")
        keys = [enrolled_keys[kid]]
    else:
        keys = list(enrolled_keys.values())
    for jwk in keys:
        try:
            _verify_signature(token, _public_jwk(jwk))
            break
        except InvalidProof:
            continue
    else:
        raise InvalidProof("Client assertion is not signed by an enrolled key")
    audience = claims.get("aud")
    if (
        claims.get("iss") != client_id
        or claims.get("sub") != client_id
        or (audience != issuer and audience != [issuer])
    ):
        raise InvalidProof("Client assertion identity or audience does not match")
    if "nbf" in claims:
        raise InvalidProof("Unexpected client assertion start time")
    iat, exp = claims.get("iat"), claims.get("exp")
    if type(iat) is not int or type(exp) is not int or not 0 < exp - iat <= _WINDOW:
        raise InvalidProof("Invalid client assertion lifetime")
    assertion = ReplayEvidence("client_assertion", client_id, _jti_digest(claims), iat, exp)
    assertion.check_time(primary_now)
    return assertion
