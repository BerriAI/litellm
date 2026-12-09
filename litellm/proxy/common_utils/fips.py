import os
import threading
from collections.abc import Mapping
from typing import Final

from litellm.llms.custom_httpx.http_handler import exclude_rsa_key_exchange_and_chacha20
from litellm.proxy.auth.master_key_boot_check import SALT_KEY_ENV_VAR
from litellm.proxy.common_utils.fips_jwt import compute_jwt_hmac_in_fips_provider
from litellm.secret_managers.main import str_to_bool

FIPS_MODE_SETTING: Final = "fips_mode"
FIPS_MODE_ENV_VAR: Final = "LITELLM_FIPS_MODE"
_KEY_DERIVATION_KEY_MIN_BYTES: Final = 14
KEY_DERIVATION_KEY_RULE: Final = (
    f"at least {_KEY_DERIVATION_KEY_MIN_BYTES * 8} bits ({_KEY_DERIVATION_KEY_MIN_BYTES} bytes)"
)
_SETTING: Final = f"general_settings.{FIPS_MODE_SETTING}"
_NEW_SALT_KEY: Final = f"{SALT_KEY_ENV_VAR}=sk-$(openssl rand -hex 32)"
_FIPS_MODE_ACTIVE: Final = threading.Event()


class FipsModeError(Exception):
    pass


def key_derivation_key(salt_key: str) -> bytes | None:
    """The key fips_mode derives its keys from, the UTF-8 bytes of salt_key as given (bytes an environment variable
    could not decode are kept as they were). None when that is under 112 bits (14 bytes)."""
    key: Final = salt_key.encode("utf-8", "surrogateescape")
    return key if len(key) >= _KEY_DERIVATION_KEY_MIN_BYTES else None


def fips_mode_setting(general_settings: Mapping[str, object]) -> bool | None:
    """general_settings.fips_mode as a boolean: False when the key is absent, None when it is not a boolean, including
    a key with no value."""
    if FIPS_MODE_SETTING not in general_settings:
        return False
    value: Final = general_settings[FIPS_MODE_SETTING]
    if isinstance(value, bool):
        return value
    return str_to_bool(value) if isinstance(value, str) else None


def fips_mode_env() -> bool | None:
    """LITELLM_FIPS_MODE as a boolean: False when it is not set, None when it is not a boolean."""
    value: Final = os.getenv(FIPS_MODE_ENV_VAR)
    return False if value is None else str_to_bool(value)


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


def fips_mode_refusal(general_settings: Mapping[str, object]) -> str | None:
    """Why the proxy must not start: general_settings.fips_mode or LITELLM_FIPS_MODE is not a boolean, or either is on
    but Python's or the cryptography library's OpenSSL does not enforce FIPS, or LITELLM_SALT_KEY is not set or gives
    a key_derivation_key under 112 bits. None when it may start."""
    env: Final = fips_mode_env()
    if env is None:
        return f"{FIPS_MODE_ENV_VAR}={os.getenv(FIPS_MODE_ENV_VAR)!r} is not a boolean. Set it to true or false, or unset it."
    setting: Final = fips_mode_setting(general_settings)
    if setting is None:
        value: Final = general_settings.get(FIPS_MODE_SETTING)
        if value is None:
            return (
                f"{_SETTING} has no value: it is empty, or an os.environ/ reference to a variable that is not set. "
                "Set it to true or false, or remove it."
            )
        return f"{_SETTING}={value!r} is not a boolean. Set it to true or false, or remove it."
    if not setting and not env:
        return None
    source: Final = _SETTING if setting else FIPS_MODE_ENV_VAR
    if not openssl_enforces_fips():
        return (
            f"{source} is on but OpenSSL does not enforce FIPS. Run the proxy on an OpenSSL with its FIPS "
            f"provider active and default_properties = fips=yes, or turn {source} off."
        )
    if not cryptography_enforces_fips():
        return (
            f"{source} is on but the cryptography library's OpenSSL has no working FIPS provider. Build it "
            "against the system OpenSSL (pip install --no-binary cryptography cryptography), or turn "
            f"{source} off."
        )
    salt_key: Final = os.getenv(SALT_KEY_ENV_VAR)
    if salt_key is None:
        return (
            f"{source} is on but {SALT_KEY_ENV_VAR} is not set. fips_mode derives its encryption keys from it and "
            f"never from the master key, which also signs tokens. Set {_NEW_SALT_KEY}, or turn {source} off."
        )
    if key_derivation_key(salt_key) is None:
        return (
            f"{source} is on but {SALT_KEY_ENV_VAR} is too short. fips_mode derives its encryption keys from it, "
            f"so it must be {KEY_DERIVATION_KEY_RULE}. Set {_NEW_SALT_KEY}, or turn {source} off."
        )
    return None


def enforce_fips_mode(general_settings: Mapping[str, object]) -> None:
    refusal: Final = fips_mode_refusal(general_settings)
    if refusal is not None:
        raise FipsModeError(refusal)
    active: Final = fips_mode_setting(general_settings) is True or fips_mode_env() is True
    exclude_rsa_key_exchange_and_chacha20(active)
    if active:
        _FIPS_MODE_ACTIVE.set()
    else:
        _FIPS_MODE_ACTIVE.clear()
    compute_jwt_hmac_in_fips_provider(fips_mode_active())


def enforce_fips_mode_from_environment() -> None:
    """Before the config is read: when LITELLM_FIPS_MODE is set, hold the process to it as enforce_fips_mode does, so
    what startup does before it has a config, fetching that config from a bucket included, already runs in fips_mode.
    A config cannot say so in time, because general_settings.fips_mode is read from it. The RDS IAM token and the KMS
    decrypt of environment variables call this too, for the gateway, backend, and migrations processes and the image
    entrypoint, which reach them without run_server."""
    if fips_mode_env() is not False:
        enforce_fips_mode({})


def fips_mode_active() -> bool:
    """Whether general_settings.fips_mode was on when enforce_fips_mode last accepted it."""
    return _FIPS_MODE_ACTIVE.is_set()
