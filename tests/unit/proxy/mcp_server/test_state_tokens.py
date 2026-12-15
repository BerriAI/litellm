import _hashlib
import base64
import hmac
import json
import os
from typing import Final

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from litellm.proxy.mcp_server.outbound_credentials.result import Error, Ok
from litellm.proxy.mcp_server.state_tokens import StateTokenError, open_state, seal_state
from tests.unit.proxy.conftest import start_as_fips_build


@pytest.fixture(autouse=True)
def state_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "synthetic-shared-pagination-key")


def test_state_is_portable_repeatable_and_preserves_json() -> None:
    value: Final = {"caller": "user-a", "upstream": {"cursor": "opaque+/=", "offset": 3}, "revision": "r1"}
    sealed: Final = seal_state(value, purpose="pagination", expires_at=200, now=100)
    assert isinstance(sealed, Ok)
    assert open_state(sealed.ok, purpose="pagination", now=150) == Ok(value)
    assert open_state(sealed.ok, purpose="pagination", now=199) == Ok(value)
    assert "user-a" not in sealed.ok


def test_sealing_the_same_state_uses_distinct_nonces() -> None:
    first: Final = seal_state("same", purpose="pagination", expires_at=200, now=100)
    second: Final = seal_state("same", purpose="pagination", expires_at=200, now=100)
    assert isinstance(first, Ok) and isinstance(second, Ok)
    assert first.ok != second.ok
    assert open_state(first.ok, purpose="pagination", now=101) == Ok("same")
    assert open_state(second.ok, purpose="pagination", now=101) == Ok("same")


@pytest.mark.parametrize("purpose", ("continuation", "pagination-other", ""))
def test_state_cannot_be_opened_for_another_purpose(purpose: str) -> None:
    sealed: Final = seal_state("private", purpose="pagination", expires_at=200, now=100)
    assert isinstance(sealed, Ok)
    assert open_state(sealed.ok, purpose=purpose, now=100) == Error(StateTokenError.INVALID)


def test_rotating_the_key_invalidates_existing_state(monkeypatch: pytest.MonkeyPatch) -> None:
    sealed: Final = seal_state("private", purpose="pagination", expires_at=200, now=100)
    assert isinstance(sealed, Ok)
    monkeypatch.setenv("LITELLM_SALT_KEY", "different-synthetic-key")
    assert open_state(sealed.ok, purpose="pagination", now=100) == Error(StateTokenError.INVALID)


@pytest.mark.parametrize("missing", (True, False))
def test_master_key_cannot_replace_missing_or_empty_salt(monkeypatch: pytest.MonkeyPatch, missing: bool) -> None:
    monkeypatch.setenv("LITELLM_MASTER_KEY", "synthetic-master-key")
    if missing:
        monkeypatch.delenv("LITELLM_SALT_KEY")
    else:
        monkeypatch.setenv("LITELLM_SALT_KEY", "")
    assert seal_state("private", purpose="pagination", expires_at=200, now=100) == Error(StateTokenError.MISSING_KEY)
    assert open_state("forged", purpose="pagination", now=100) == Error(StateTokenError.MISSING_KEY)


@pytest.mark.parametrize("now", (200, 201))
def test_state_expires_at_the_deadline(now: int) -> None:
    sealed: Final = seal_state("private", purpose="pagination", expires_at=200, now=100)
    assert isinstance(sealed, Ok)
    assert open_state(sealed.ok, purpose="pagination", now=now) == Error(StateTokenError.EXPIRED)
    assert seal_state("private", purpose="pagination", expires_at=200, now=now) == Error(StateTokenError.EXPIRED)


def test_altered_ciphertext_is_rejected() -> None:
    sealed: Final = seal_state("private", purpose="pagination", expires_at=200, now=100)
    assert isinstance(sealed, Ok)
    prefix, encoded = sealed.ok.split(".", 1)
    raw: Final = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    altered: Final = bytes((raw[0] ^ 1,)) + raw[1:]
    token: Final = prefix + "." + base64.urlsafe_b64encode(altered).decode("ascii").rstrip("=")
    assert open_state(token, purpose="pagination", now=100) == Error(StateTokenError.INVALID)


@pytest.mark.parametrize(
    "token", ("", "forged", "mcp_state_v2.abc", "mcp_state_v1.!", "mcp_state_v1.YQ", "mcp_state_v1.é")
)
def test_malformed_state_is_rejected(token: str) -> None:
    assert open_state(token, purpose="pagination", now=100) == Error(StateTokenError.INVALID)


def test_excessive_state_is_rejected() -> None:
    assert seal_state("x" * 65536, purpose="pagination", expires_at=200, now=100) == Error(StateTokenError.TOO_LARGE)
    assert seal_state("x" * 50000, purpose="pagination", expires_at=200, now=100) == Error(StateTokenError.TOO_LARGE)
    assert open_state("x" * 65537, purpose="pagination", now=100) == Error(StateTokenError.TOO_LARGE)


def test_compact_listing_round_trip_obeys_expiry_and_size_limits() -> None:
    value: Final = "listing-page-" * 4200
    sealed: Final = seal_state(value, purpose="pagination", expires_at=200, now=100, compact_listing=True)
    assert isinstance(sealed, Ok)
    assert len(sealed.ok) <= 65536
    assert open_state(sealed.ok, purpose="pagination", now=199) == Ok(value)
    assert open_state(sealed.ok, purpose="pagination", now=200) == Error(StateTokenError.EXPIRED)
    oversized: Final = seal_state(value * 2, purpose="pagination", expires_at=200, now=100, compact_listing=True)
    assert oversized == Error(StateTokenError.TOO_LARGE)


def test_empty_purpose_cannot_mint_state() -> None:
    assert seal_state("private", purpose="", expires_at=200, now=100) == Error(StateTokenError.INVALID)


_FIPS_SALT_KEY: Final = "sk-" + bytes(range(32)).hex()
_needs_shared_openssl: Final = pytest.mark.skipif(
    not hasattr(_hashlib, "__file__"), reason="this Python links OpenSSL statically, out of ctypes reach"
)


def _sealed(token: str) -> bytes:
    encoded: Final = token.removeprefix("mcp_state_v1.")
    return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))


@_needs_shared_openssl
@pytest.mark.usefixtures("fips_mode")
def test_fips_mode_seals_state_under_a_kbkdf_key_for_its_purpose_with_a_nonce_from_openssl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", _FIPS_SALT_KEY)
    monkeypatch.setattr(os, "urandom", bytes)
    value: Final = {"caller": "user-a", "upstream": {"cursor": "opaque+/=", "offset": 3}}
    first: Final = seal_state(value, purpose="pagination", expires_at=200, now=100)
    second: Final = seal_state(value, purpose="pagination", expires_at=200, now=100)
    assert isinstance(first, Ok) and isinstance(second, Ok)
    sealed: Final = _sealed(first.ok)
    fixed_input: Final = (1).to_bytes(4, "big") + b"litellm:mcp:state:v1\x00pagination" + (256).to_bytes(4, "big")
    key: Final = hmac.digest(_FIPS_SALT_KEY.encode(), fixed_input, "sha256")
    assert json.loads(AESGCM(key).decrypt(sealed[:12], sealed[12:], None)) == {"expires_at": 200, "value": value}
    assert sealed[:12] not in (bytes(12), _sealed(second.ok)[:12])
    assert open_state(first.ok, purpose="pagination", now=150) == Ok(value)
    assert open_state(first.ok, purpose="pagination-other", now=150) == Error(StateTokenError.INVALID)
    assert open_state(first.ok, purpose="pagination", now=200) == Error(StateTokenError.EXPIRED)


@_needs_shared_openssl
def test_state_opens_only_in_the_fips_mode_that_sealed_it(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", _FIPS_SALT_KEY)
    standard: Final = seal_state("private", purpose="pagination", expires_at=200, now=100)
    request.getfixturevalue("fips_mode")
    monkeypatch.setenv("LITELLM_SALT_KEY", _FIPS_SALT_KEY)
    fips: Final = seal_state("private", purpose="pagination", expires_at=200, now=100)
    assert isinstance(standard, Ok) and isinstance(fips, Ok)
    assert open_state(standard.ok, purpose="pagination", now=100) == Error(StateTokenError.INVALID)
    start_as_fips_build(monkeypatch, False)
    assert open_state(fips.ok, purpose="pagination", now=100) == Error(StateTokenError.INVALID)
    assert open_state(standard.ok, purpose="pagination", now=100) == Ok("private")
