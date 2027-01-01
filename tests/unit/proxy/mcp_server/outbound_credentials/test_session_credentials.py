"""Tests for the session-token KDF and the edge/token-endpoint resolvers."""

import _hashlib
import hmac
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.utils import base64url_decode, base64url_encode
from pydantic import SecretStr

from litellm.proxy.mcp_server.outbound_credentials.bridge_credentials import (
    envelope_keys_from_master_key,
)
from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
    NotSessionBearer,
    SessionBearerAdmitted,
    SessionBearerInvalid,
    SessionRefreshInvalid,
    SessionRefreshOpened,
    SessionSigningConfigError,
    is_session_bearer_shaped,
    open_session_refresh_bearer,
    resolve_session_bearer,
    resolve_session_signing_keys,
    session_keys_from_master_key,
)
from litellm.proxy.mcp_server.outbound_credentials.session_token import (
    SESSION_TTL_SECONDS,
    AsymmetricSessionKeys,
    MintedSessionToken,
    SessionKeys,
    SessionPrincipal,
    mint_session_refresh_token,
    mint_session_token,
    session_public_key_pem,
)

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
MASTER_KEY = "sk-master-key-for-tests"
KEYS = session_keys_from_master_key(MASTER_KEY)
PRINCIPAL = SessionPrincipal(user_id="user-123", client_id="llm_client_abc")


def _access_token() -> str:
    minted = mint_session_token(PRINCIPAL, KEYS, NOW)
    assert isinstance(minted, MintedSessionToken)
    return minted.token.get_secret_value()


def _refresh_token() -> str:
    minted = mint_session_refresh_token(PRINCIPAL, KEYS, NOW)
    assert isinstance(minted, MintedSessionToken)
    return minted.token.get_secret_value()


def _corrupt_signature(token: str) -> str:
    unsigned, signature = token.rsplit(".", 1)
    raw = base64url_decode(signature)
    return f"{unsigned}.{base64url_encode(bytes((raw[0] ^ 0x01,)) + raw[1:]).decode()}"


def test_kdf_is_deterministic_and_key_length_is_256_bit():
    again = session_keys_from_master_key(MASTER_KEY)
    assert again.signing_key.get_secret_value() == KEYS.signing_key.get_secret_value()
    assert len(bytes.fromhex(KEYS.signing_key.get_secret_value())) == 32


def test_kdf_domain_separated_from_envelope_keys():
    envelope_keys = envelope_keys_from_master_key(MASTER_KEY)
    session_signing = KEYS.signing_key.get_secret_value()
    assert session_signing != envelope_keys.signing_key.get_secret_value()
    assert session_signing != envelope_keys.encryption_key.get_secret_value()


def test_kdf_differs_across_master_keys():
    other = session_keys_from_master_key("sk-a-different-master-key")
    assert other.signing_key.get_secret_value() != KEYS.signing_key.get_secret_value()


@pytest.mark.parametrize(
    "value,expected",
    [
        ("Bearer sk-9876", False),
        ("sk-9876", False),
        ("Bearer llm_env_abc", False),
        ("Bearer llm_refresh_abc", False),
        ("llm_session_abc", True),
        ("Bearer llm_session_abc", True),
        ("bearer llm_srefresh_abc", True),
    ],
)
def test_is_session_bearer_shaped(value, expected):
    assert is_session_bearer_shaped(value) is expected


def test_resolve_admits_valid_access_token_with_and_without_scheme():
    token = _access_token()
    for value in (token, f"Bearer {token}", f"bearer {token}"):
        result = resolve_session_bearer(value, KEYS, NOW)
        assert isinstance(result, SessionBearerAdmitted)
        assert result.principal == PRINCIPAL


def test_resolve_passes_non_session_bearers_through():
    for value in ("Bearer sk-9876", "Bearer llm_env_whatever", "Bearer eyJhbGciOi"):
        assert isinstance(resolve_session_bearer(value, KEYS, NOW), NotSessionBearer)


def test_resolve_fails_expired_token_closed_and_flags_expiry():
    token = _access_token()
    later = NOW + timedelta(seconds=SESSION_TTL_SECONDS + 1)
    result = resolve_session_bearer(f"Bearer {token}", KEYS, later)
    assert isinstance(result, SessionBearerInvalid)
    assert result.expired is True


def test_resolve_fails_tampered_token_closed_without_expiry_flag():
    token = _access_token()
    result = resolve_session_bearer(f"Bearer {_corrupt_signature(token)}", KEYS, NOW)
    assert isinstance(result, SessionBearerInvalid)
    assert result.expired is False


def test_resolve_rejects_refresh_token_at_the_edge():
    result = resolve_session_bearer(f"Bearer {_refresh_token()}", KEYS, NOW)
    assert isinstance(result, SessionBearerInvalid)
    assert result.expired is False


def test_resolve_wrong_master_key_fails_closed():
    other_keys = session_keys_from_master_key("sk-rotated-master-key")
    result = resolve_session_bearer(f"Bearer {_access_token()}", other_keys, NOW)
    assert isinstance(result, SessionBearerInvalid)


def test_refresh_grant_opens_for_the_issued_client():
    result = open_session_refresh_bearer(_refresh_token(), KEYS, NOW, expected_client_id="llm_client_abc")
    assert isinstance(result, SessionRefreshOpened)
    assert result.principal == PRINCIPAL


def test_refresh_grant_rejects_a_different_client():
    result = open_session_refresh_bearer(_refresh_token(), KEYS, NOW, expected_client_id="llm_client_other")
    assert isinstance(result, SessionRefreshInvalid)


def test_refresh_grant_rejects_access_token_presented_as_refresh():
    result = open_session_refresh_bearer(_access_token(), KEYS, NOW, expected_client_id="llm_client_abc")
    assert isinstance(result, SessionRefreshInvalid)


def _rsa_private_pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def test_absent_signing_setting_keeps_the_master_key_hs256_default():
    resolved = resolve_session_signing_keys(MASTER_KEY, None)
    assert isinstance(resolved, SessionKeys)
    assert resolved.signing_key.get_secret_value() == KEYS.signing_key.get_secret_value()


def test_rs256_signing_setting_resolves_inline_pem_material():
    pem = _rsa_private_pem()
    resolved = resolve_session_signing_keys(
        MASTER_KEY,
        {"algorithm": "RS256", "kid": "2026-01", "private_key": pem},
    )
    assert isinstance(resolved, AsymmetricSessionKeys)
    assert resolved.kid == "2026-01"
    minted = mint_session_token(PRINCIPAL, resolved, NOW)
    assert isinstance(minted, MintedSessionToken)
    admitted = resolve_session_bearer(f"Bearer {minted.token.get_secret_value()}", resolved, NOW)
    assert isinstance(admitted, SessionBearerAdmitted)


def test_rs256_signing_setting_resolves_env_reference(monkeypatch):
    monkeypatch.setenv("MCP_SESSION_PRIVATE_KEY", _rsa_private_pem())
    resolved = resolve_session_signing_keys(
        MASTER_KEY,
        {"algorithm": "RS256", "kid": "2026-01", "private_key": "os.environ/MCP_SESSION_PRIVATE_KEY"},
    )
    assert isinstance(resolved, AsymmetricSessionKeys)


def test_rs256_signing_setting_resolves_previous_public_keys():
    old_pem = _rsa_private_pem()
    old_keys = AsymmetricSessionKeys(private_key_pem=SecretStr(old_pem), kid="2025-06")
    resolved = resolve_session_signing_keys(
        MASTER_KEY,
        {
            "algorithm": "RS256",
            "kid": "2026-01",
            "private_key": _rsa_private_pem(),
            "previous_public_keys": [{"kid": "2025-06", "public_key": session_public_key_pem(old_keys)}],
        },
    )
    assert isinstance(resolved, AsymmetricSessionKeys)
    minted = mint_session_token(PRINCIPAL, old_keys, NOW)
    assert isinstance(minted, MintedSessionToken)
    admitted = resolve_session_bearer(f"Bearer {minted.token.get_secret_value()}", resolved, NOW)
    assert isinstance(admitted, SessionBearerAdmitted)


@pytest.mark.parametrize(
    "raw",
    [
        {"algorithm": "HS512", "kid": "k", "private_key": "irrelevant"},
        {"algorithm": "RS256", "kid": "k"},
        {"algorithm": "RS256", "kid": "k", "private_key": "not a pem"},
        {"algorithm": "RS256", "kid": "k", "private_key": "os.environ/UNSET_MCP_SESSION_KEY_VAR"},
        {"algorithm": "RS256", "kid": "k", "private_key": "x", "unexpected": True},
        "not-a-mapping",
    ],
)
def test_defective_signing_setting_fails_closed_never_falls_back_to_hs256(raw):
    resolved = resolve_session_signing_keys(MASTER_KEY, raw)
    assert isinstance(resolved, SessionSigningConfigError)


def test_signing_config_error_detail_never_leaks_key_material():
    pem = _rsa_private_pem()
    resolved = resolve_session_signing_keys(
        MASTER_KEY,
        {"algorithm": "RS256", "kid": "k", "private_key": pem, "unexpected": True},
    )
    assert isinstance(resolved, SessionSigningConfigError)
    assert pem.splitlines()[1] not in resolved.detail


def test_session_key_without_fips_stays_the_scrypt_key_of_the_master_key() -> None:
    keys: Final = session_keys_from_master_key(MASTER_KEY)
    assert keys.signing_key.get_secret_value() == "990dce331d97862e3af47815b707c42923fc760e6740d4a77a81583a206f339d"


@pytest.mark.usefixtures("openssl_enforcing_fips")
def test_session_key_on_a_fips_openssl_without_fips_mode_stays_the_scrypt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    keys: Final = session_keys_from_master_key(MASTER_KEY)
    assert keys.signing_key.get_secret_value() == "990dce331d97862e3af47815b707c42923fc760e6740d4a77a81583a206f339d"


def _fips_keys(master_key: str) -> tuple[str, str, str]:
    envelope_keys_from_master_key.cache_clear()
    session_keys_from_master_key.cache_clear()
    envelope: Final = envelope_keys_from_master_key(master_key)
    session: Final = session_keys_from_master_key(master_key)
    return (
        envelope.signing_key.get_secret_value(),
        envelope.encryption_key.get_secret_value(),
        session.signing_key.get_secret_value(),
    )


_needs_shared_openssl: Final = pytest.mark.skipif(
    not hasattr(_hashlib, "__file__"), reason="this Python links OpenSSL statically, out of ctypes reach"
)


@_needs_shared_openssl
@pytest.mark.usefixtures("fips_mode_on")
def test_keys_under_fips_come_from_the_salt_key_are_distinct_and_the_same_on_every_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    salt_key: Final = "sk-" + "5a" * 32
    monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    first: Final = _fips_keys(MASTER_KEY)
    assert first == _fips_keys(MASTER_KEY)
    assert len(set(first)) == 3, first
    labels: Final = (
        b"litellm-mcp-bridge:envelope-signing:",
        b"litellm-mcp-bridge:envelope-encryption:",
        b"litellm-mcp-gateway:session-signing:",
    )
    assert first == tuple(
        hmac.digest(
            salt_key.encode(),
            (1).to_bytes(4, "big") + label + b"\x00" + MASTER_KEY.encode() + (256).to_bytes(4, "big"),
            "sha256",
        ).hex()
        for label in labels
    )


@_needs_shared_openssl
@pytest.mark.usefixtures("fips_mode_on")
def test_keys_under_fips_all_change_when_the_master_key_rotates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-" + "5a" * 32)
    before: Final = _fips_keys(MASTER_KEY)
    after: Final = _fips_keys("sk-a-different-master-key")
    assert set(before).isdisjoint(after), (before, after)


@pytest.mark.usefixtures("fips_mode_on")
def test_session_key_under_fips_refuses_an_unset_salt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    with pytest.raises(ValueError, match="LITELLM_SALT_KEY"):
        session_keys_from_master_key(MASTER_KEY)


def test_session_token_round_trips_user_created_at_and_iat() -> None:
    from litellm.proxy.mcp_server.outbound_credentials.session_token import (
        token_predates_user,
        utc_timestamp_us,
    )

    created_first = datetime(2026, 6, 1, 12, 0, 0, 100_000, tzinfo=timezone.utc)
    created_same_second = datetime(2026, 6, 1, 12, 0, 0, 900_000, tzinfo=timezone.utc)
    created_later = datetime(2026, 6, 1, 12, 0, 2, 0, tzinfo=timezone.utc)
    keys = session_keys_from_master_key(MASTER_KEY)
    stamped = SessionPrincipal(
        user_id="user-1",
        client_id="client-1",
        user_created_at=utc_timestamp_us(created_first),
    )
    access = mint_session_token(stamped, keys, created_first)
    refresh = mint_session_refresh_token(stamped, keys, created_first, family="fam-1")

    admitted = resolve_session_bearer(f"Bearer {access.token.get_secret_value()}", keys, created_first)
    assert isinstance(admitted, SessionBearerAdmitted)
    assert admitted.principal.user_created_at == utc_timestamp_us(created_first)
    assert admitted.iat == int(created_first.timestamp())

    opened = open_session_refresh_bearer(
        refresh.token.get_secret_value(), keys, created_first, expected_client_id="client-1"
    )
    assert isinstance(opened, SessionRefreshOpened)
    assert opened.principal.user_created_at == utc_timestamp_us(created_first)
    assert opened.iat == int(created_first.timestamp())

    assert not token_predates_user(
        created_first, token_user_created_at=admitted.principal.user_created_at, token_iat=admitted.iat
    )
    assert token_predates_user(
        created_same_second, token_user_created_at=admitted.principal.user_created_at, token_iat=admitted.iat
    )
    assert token_predates_user(None, token_user_created_at=admitted.principal.user_created_at, token_iat=admitted.iat)
    assert token_predates_user(created_later, token_user_created_at=None, token_iat=int(created_first.timestamp()))
    assert not token_predates_user(created_first, token_user_created_at=None, token_iat=int(created_first.timestamp()))
    assert not token_predates_user(None, token_user_created_at=None, token_iat=int(created_first.timestamp()))
