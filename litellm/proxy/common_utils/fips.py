import os
import threading
from collections.abc import Mapping
from typing import Final

from pydantic import SecretStr

from litellm.llms.custom_httpx.http_handler import exclude_rsa_key_exchange_and_chacha20
from litellm.proxy.auth.master_key_boot_check import SALT_KEY_ENV_VAR
from litellm.proxy.common_utils.fips_jwt import compute_jwt_hmac_in_fips_provider
from litellm.proxy.common_utils.fips_sigv4 import (
    FIPS_MODE_ENV_VAR,
    MIN_HMAC_KEY_BYTES,
    compute_sigv4_hmac_in_fips_provider,
    fips_mode_environment_variable_is_on,
)
from litellm.secret_managers.main import str_to_bool

FIPS_MODE_SETTING: Final = "fips_mode"
KEY_DERIVATION_KEY_RULE: Final = f"at least {MIN_HMAC_KEY_BYTES * 8} bits ({MIN_HMAC_KEY_BYTES} bytes)"
_SETTING: Final = f"general_settings.{FIPS_MODE_SETTING}"
_NEW_KEY: Final = "sk-$(openssl rand -hex 32)"
_NEW_SALT_KEY: Final = f"{SALT_KEY_ENV_VAR}={_NEW_KEY}"
_FIPS_MODE_ACTIVE: Final = threading.Event()


class FipsModeError(Exception):
    pass


def key_derivation_key(salt_key: str) -> bytes | None:
    """The key fips_mode derives its keys from, the UTF-8 bytes of salt_key as given (bytes an environment variable
    could not decode are kept as they were). None when that is under 112 bits (14 bytes)."""
    key: Final = salt_key.encode("utf-8", "surrogateescape")
    return key if len(key) >= MIN_HMAC_KEY_BYTES else None


def _config_fips_mode(general_settings: Mapping[str, object]) -> bool | None:
    value: Final = general_settings.get(FIPS_MODE_SETTING, False)
    if isinstance(value, bool):
        return value
    return str_to_bool(value) if isinstance(value, str) else None


def fips_mode_setting(general_settings: Mapping[str, object]) -> bool | None:
    """Whether fips_mode is on: general_settings.fips_mode as a boolean, False when the key is absent and None when it
    is not a boolean, including a key with no value. LITELLM_FIPS_MODE=true turns on what the config leaves off."""
    setting: Final = _config_fips_mode(general_settings)
    return True if setting is False and fips_mode_environment_variable_is_on() else setting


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


def fips_mode_refusal(general_settings: Mapping[str, object], master_key: SecretStr | None = None) -> str | None:
    """Why the proxy must not start: general_settings.fips_mode is not a boolean, or fips_mode is on but Python's or the
    cryptography library's OpenSSL does not enforce FIPS, or LITELLM_SALT_KEY is not set or gives a key_derivation_key
    under 112 bits, or the master key, which signs dashboard sessions with HMAC, is under 112 bits. None when it may
    start."""
    setting: Final = fips_mode_setting(general_settings)
    if setting is None:
        value: Final = general_settings.get(FIPS_MODE_SETTING)
        if value is None:
            return (
                f"{_SETTING} has no value: it is empty, or an os.environ/ reference to a variable that is not set. "
                "Set it to true or false, or remove it."
            )
        return f"{_SETTING}={value!r} is not a boolean. Set it to true or false, or remove it."
    if not setting:
        return None
    on: Final = _SETTING if _config_fips_mode(general_settings) else FIPS_MODE_ENV_VAR
    if not openssl_enforces_fips():
        return (
            f"{on} is on but OpenSSL does not enforce FIPS. Run the proxy on an OpenSSL with its FIPS "
            f"provider active and default_properties = fips=yes, or turn {on} off."
        )
    if not cryptography_enforces_fips():
        return (
            f"{on} is on but the cryptography library's OpenSSL has no working FIPS provider. Build it "
            "against the system OpenSSL (pip install --no-binary cryptography cryptography), or turn "
            f"{on} off."
        )
    salt_key: Final = os.getenv(SALT_KEY_ENV_VAR)
    if salt_key is None:
        return (
            f"{on} is on but {SALT_KEY_ENV_VAR} is not set. fips_mode derives its encryption keys from it and "
            f"never from the master key, which also signs tokens. Set {_NEW_SALT_KEY}, or turn {on} off."
        )
    if key_derivation_key(salt_key) is None:
        return (
            f"{on} is on but {SALT_KEY_ENV_VAR} is too short. fips_mode derives its encryption keys from it, "
            f"so it must be {KEY_DERIVATION_KEY_RULE}. Set {_NEW_SALT_KEY}, or turn {on} off."
        )
    if (
        master_key is not None
        and len(master_key.get_secret_value().encode("utf-8", "surrogateescape")) < MIN_HMAC_KEY_BYTES
    ):
        return (
            f"{on} is on but the master key is too short. It signs dashboard sessions with HMAC, so fips_mode "
            f"needs it to be {KEY_DERIVATION_KEY_RULE}. Set a new master key such as {_NEW_KEY}, or turn {on} off. "
            f"Stored secrets stay readable, since fips_mode encrypts them with {SALT_KEY_ENV_VAR}."
        )
    return None


def enforce_fips_mode(general_settings: Mapping[str, object], master_key: SecretStr | None = None) -> None:
    refusal: Final = fips_mode_refusal(general_settings, master_key=master_key)
    if refusal is not None:
        raise FipsModeError(refusal)
    active: Final = fips_mode_setting(general_settings) is True
    exclude_rsa_key_exchange_and_chacha20(active)
    if active:
        _FIPS_MODE_ACTIVE.set()
    else:
        _FIPS_MODE_ACTIVE.clear()
    compute_jwt_hmac_in_fips_provider(fips_mode_active())
    compute_sigv4_hmac_in_fips_provider(fips_mode_active())


def fips_mode_active() -> bool:
    """Whether general_settings.fips_mode was on when enforce_fips_mode last accepted it."""
    return _FIPS_MODE_ACTIVE.is_set()
