from __future__ import annotations

import base64
import binascii
import os
import zlib
from enum import Enum
from typing import Final

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from litellm.proxy.common_utils.encrypt_decrypt_utils import fips_open_with_derived_key, fips_seal_with_derived_key
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.proxy.mcp_server.outbound_credentials.result import Error, Ok, Result

_PREFIX: Final = "mcp_state_v1."
_MAX_TOKEN_LENGTH: Final = 65536
_NONCE_BYTES: Final = 12
_KEY_LABEL: Final = b"litellm:mcp:state:v1"


class StateTokenError(str, Enum):
    MISSING_KEY = "Set the same LITELLM_SALT_KEY on every replica to enable pagination"
    INVALID = "Invalid pagination state; start a fresh listing"
    EXPIRED = "Pagination state expired; start a fresh listing"
    TOO_LARGE = "Pagination state exceeds the supported size"


class _Envelope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    expires_at: int
    value: JsonValue


def _salt_key(purpose: str) -> Result[str, StateTokenError]:
    salt_key: Final = os.getenv("LITELLM_SALT_KEY")
    if not salt_key:
        return Error(StateTokenError.MISSING_KEY)
    if not purpose:
        return Error(StateTokenError.INVALID)
    return Ok(salt_key)


def _standard_cipher(salt_key: str, purpose: str) -> AESGCM:
    key: Final = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_KEY_LABEL,
        info=purpose.encode("utf-8"),
    ).derive(salt_key.encode("utf-8"))
    return AESGCM(key)


def _seal(salt_key: str, purpose: str, plaintext: bytes) -> bytes | None:
    if fips_mode_active():
        return fips_seal_with_derived_key(salt_key, _KEY_LABEL, purpose.encode("utf-8"), plaintext)
    nonce: Final = os.urandom(_NONCE_BYTES)
    return nonce + _standard_cipher(salt_key, purpose).encrypt(nonce, plaintext, (_PREFIX + purpose).encode("utf-8"))


def _open(salt_key: str, purpose: str, sealed: bytes) -> bytes:
    if fips_mode_active():
        return fips_open_with_derived_key(salt_key, _KEY_LABEL, purpose.encode("utf-8"), sealed)
    return _standard_cipher(salt_key, purpose).decrypt(
        sealed[:_NONCE_BYTES], sealed[_NONCE_BYTES:], (_PREFIX + purpose).encode("utf-8")
    )


def _pack_json_escapes(plaintext: bytes) -> bytes:
    # JSON never emits raw control bytes. Count each printable cursor character
    # once, even when the serializer has escaped every quote and backslash.
    return plaintext.replace(b"\\\\", b"\x01").replace(b'\\"', b"\x02")


def _encode_large_listing(plaintext: bytes) -> bytes:
    # Encode individual symbols only. Never match substrings across peers' cursors and session IDs.
    encoder: Final = zlib.compressobj(strategy=zlib.Z_HUFFMAN_ONLY)
    return b"\x00" + encoder.compress(plaintext) + encoder.flush()


def _decode_envelope(plaintext: bytes) -> _Envelope:
    if not plaintext.startswith(b"\x00"):
        return _Envelope.model_validate_json(plaintext)
    decoder: Final = zlib.decompressobj()
    payload: Final = decoder.decompress(plaintext[1:], max_length=_MAX_TOKEN_LENGTH + 1)
    if len(payload) > _MAX_TOKEN_LENGTH or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid compact listing")
    return _Envelope.model_validate_json(payload.replace(b"\x01", b"\\\\").replace(b"\x02", b'\\"'))


def seal_state(
    value: JsonValue, *, purpose: str, expires_at: int, now: int, compact_listing: bool = False
) -> Result[str, StateTokenError]:
    salt_key: Final = _salt_key(purpose)
    if isinstance(salt_key, Error):
        return salt_key
    if expires_at <= now:
        return Error(StateTokenError.EXPIRED)
    plaintext: Final = _Envelope(expires_at=expires_at, value=value).model_dump_json().encode("utf-8")
    payload: Final = _pack_json_escapes(plaintext) if compact_listing else plaintext
    if len(payload) > _MAX_TOKEN_LENGTH:
        return Error(StateTokenError.TOO_LARGE)
    content: Final = _encode_large_listing(payload) if compact_listing else payload
    sealed: Final = _seal(salt_key.ok, purpose, content)
    if sealed is None:
        return Error(StateTokenError.INVALID)
    token: Final = _PREFIX + base64.urlsafe_b64encode(sealed).decode("ascii").rstrip("=")
    return Error(StateTokenError.TOO_LARGE) if len(token) > _MAX_TOKEN_LENGTH else Ok(token)


def open_state(token: str, *, purpose: str, now: int) -> Result[JsonValue, StateTokenError]:
    salt_key: Final = _salt_key(purpose)
    if isinstance(salt_key, Error):
        return salt_key
    if len(token) > _MAX_TOKEN_LENGTH:
        return Error(StateTokenError.TOO_LARGE)
    if not token.startswith(_PREFIX):
        return Error(StateTokenError.INVALID)
    encoded: Final = token[len(_PREFIX) :]
    try:
        sealed: Final = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
        if len(sealed) < _NONCE_BYTES + 16 or base64.urlsafe_b64encode(sealed).decode("ascii").rstrip("=") != encoded:
            return Error(StateTokenError.INVALID)
        plaintext: Final = _open(salt_key.ok, purpose, sealed)
        envelope: Final = _decode_envelope(plaintext)
    except (binascii.Error, ValueError, InvalidTag, ValidationError, zlib.error):
        return Error(StateTokenError.INVALID)
    if envelope.expires_at <= now:
        return Error(StateTokenError.EXPIRED)
    return Ok(envelope.value)
