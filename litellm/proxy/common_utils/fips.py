import os
import threading
from typing import Final

from litellm.llms.custom_httpx.http_handler import exclude_rsa_key_exchange_and_chacha20
from litellm.proxy.auth.master_key_boot_check import SALT_KEY_ENV_VAR
from litellm.proxy.common_utils.fips_jwt import compute_jwt_hmac_in_fips_provider
from litellm.proxy.common_utils.fips_sigv4 import (
    MIN_HMAC_KEY_BYTES,
    compute_sigv4_hmac_in_fips_provider,
    fips_build,
)

KEY_DERIVATION_KEY_RULE: Final = f"at least {MIN_HMAC_KEY_BYTES * 8} bits ({MIN_HMAC_KEY_BYTES} bytes)"
_NEW_SALT_KEY: Final = f"{SALT_KEY_ENV_VAR}=sk-$(openssl rand -hex 32)"
_FIPS_MODE_ACTIVE: Final = threading.Event()


class FipsModeError(Exception):
    pass


def key_derivation_key(salt_key: str) -> bytes | None:
    """The key fips_mode derives its keys from, the UTF-8 bytes of salt_key as given (bytes an environment variable
    could not decode are kept as they were). None when that is under 112 bits (14 bytes)."""
    key: Final = salt_key.encode("utf-8", "surrogateescape")
    return key if len(key) >= MIN_HMAC_KEY_BYTES else None


def openssl_enforces_fips() -> bool:
    """Python's OpenSSL runs with FIPS-only defaults and itself refuses scrypt."""
    try:
        import _hashlib

        if _hashlib.get_fips_mode() != 1:
            return False
    except (ImportError, AttributeError, ValueError):
        return False
    try:
        _hashlib.scrypt(b"", salt=b"\0" * 16, n=2, r=1, p=1, dklen=16)
    except ValueError:
        return True
    return False


def cryptography_enforces_fips() -> bool:
    """The cryptography library's own OpenSSL runs with FIPS-only defaults and its FIPS provider can hash SHA-256."""
    try:
        from cryptography.exceptions import InternalError, UnsupportedAlgorithm
        from cryptography.hazmat.bindings._rust import openssl as rust_openssl
        from cryptography.hazmat.primitives import hashes
    except ImportError:
        return False
    try:
        if not rust_openssl.is_fips_enabled():
            return False
        hashes.Hash(hashes.SHA256()).finalize()
    except (AttributeError, InternalError, UnsupportedAlgorithm):
        return False
    return True


def fips_mode_refusal() -> str | None:
    """Why a FIPS build must not start: Python's or the cryptography library's OpenSSL does not enforce FIPS, or
    LITELLM_SALT_KEY is not set or gives a key_derivation_key under 112 bits. None when it may start, and always for a
    standard build."""
    if not fips_build():
        return None
    if not openssl_enforces_fips():
        return (
            "This FIPS build of LiteLLM needs an OpenSSL that enforces FIPS. Run it on an OpenSSL with its FIPS "
            "provider active and default_properties = fips=yes."
        )
    if not cryptography_enforces_fips():
        return (
            "This FIPS build of LiteLLM needs the cryptography library's OpenSSL to have a working FIPS provider. "
            "Build it against the system OpenSSL (pip install --no-binary cryptography cryptography)."
        )
    salt_key: Final = os.getenv(SALT_KEY_ENV_VAR)
    if salt_key is None:
        return (
            f"This FIPS build of LiteLLM needs {SALT_KEY_ENV_VAR}. fips_mode derives its encryption keys from it and "
            f"never from the master key, which also signs tokens. Set {_NEW_SALT_KEY}."
        )
    if key_derivation_key(salt_key) is None:
        return (
            f"{SALT_KEY_ENV_VAR} is too short for this FIPS build of LiteLLM. fips_mode derives its encryption keys "
            f"from it, so it must be {KEY_DERIVATION_KEY_RULE}. Set {_NEW_SALT_KEY}."
        )
    master_key: Final = os.getenv("LITELLM_MASTER_KEY")
    if master_key is not None and key_derivation_key(master_key) is None:
        return (
            f"LITELLM_MASTER_KEY is too short for this FIPS build of LiteLLM. fips_mode derives session token "
            f"encryption keys from it, so it must be {KEY_DERIVATION_KEY_RULE}."
        )
    return None


def enforce_fips_mode() -> None:
    """Turns fips_mode on in a FIPS build and off in a standard one, or raises FipsModeError when a FIPS build must
    not start."""
    refusal: Final = fips_mode_refusal()
    if refusal is not None:
        raise FipsModeError(refusal)
    active: Final = fips_build()
    exclude_rsa_key_exchange_and_chacha20(active)
    if active:
        _FIPS_MODE_ACTIVE.set()
    else:
        _FIPS_MODE_ACTIVE.clear()
    compute_jwt_hmac_in_fips_provider(fips_mode_active())
    compute_sigv4_hmac_in_fips_provider(fips_mode_active())


def fips_mode_active() -> bool:
    """Whether enforce_fips_mode last accepted a FIPS build."""
    return _FIPS_MODE_ACTIVE.is_set()
