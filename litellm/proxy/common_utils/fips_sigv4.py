import hmac
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from botocore.auth import BaseSigner

# SP 800-131A Rev. 2 Table 9: HMAC keys shorter than 112 bits are disallowed.
MIN_HMAC_KEY_BYTES: Final = 14
_SIGN: Final = "_sign"
# With awscrt installed, botocore maps these names to its CRT signers, which sign in awscrt's own bundled AWS-LC.
_PYTHON_SIGNERS: Final = {
    "v4": "SigV4Auth",
    "v4-query": "SigV4QueryAuth",
    "s3v4": "S3SigV4Auth",
    "s3v4-query": "S3SigV4QueryAuth",
}
_REPLACED_SIGN: Final[dict[str, Callable[..., bytes | str]]] = {}  # mutable-ok: put back when disabled
_REPLACED_SIGNERS: Final[dict[str, "type[BaseSigner]"]] = {}  # mutable-ok: put back when disabled


def _provider_sign(signer: object, key: bytes, msg: str, hex: bool = False) -> bytes | str:
    if len(key) < MIN_HMAC_KEY_BYTES:
        raise ValueError("fips_mode needs an AWS secret access key of at least 10 characters")
    tag: Final = hmac.digest(key, msg.encode("utf-8"), "sha256")
    return tag.hex() if hex else tag


def compute_sigv4_hmac_in_fips_provider(enabled: bool) -> None:
    """When enabled, botocore computes each SigV4 HMAC-SHA256 with the one-shot hmac.digest, which OpenSSL runs in the
    FIPS provider's HMAC service, and signs with its Python signers where awscrt had replaced them. botocore's own
    hmac.new uses the legacy HMAC_Init_ex. When not enabled, botocore gets back the _sign and signers this replaced."""
    if enabled == bool(_REPLACED_SIGN):
        return
    from botocore import auth

    if not enabled:
        setattr(auth.SigV4Auth, _SIGN, _REPLACED_SIGN.pop(_SIGN))
        auth.AUTH_TYPE_MAPS.update(_REPLACED_SIGNERS)
        _REPLACED_SIGNERS.clear()
        return
    _REPLACED_SIGN[_SIGN] = vars(auth.SigV4Auth)[_SIGN]
    _REPLACED_SIGNERS.update({name: auth.AUTH_TYPE_MAPS[name] for name in _PYTHON_SIGNERS})
    setattr(auth.SigV4Auth, _SIGN, _provider_sign)
    auth.AUTH_TYPE_MAPS.update({name: getattr(auth, class_name) for name, class_name in _PYTHON_SIGNERS.items()})


def fips_build() -> bool:
    """Whether LiteLLM's Rust layer was built with the AWS-LC FIPS module, as the FIPS image builds it. A FIPS build
    runs in fips_mode, and nothing else turns fips_mode on or off."""
    from litellm.rust_bridge import _native

    return _native.fips_build()


def compute_sigv4_hmac_in_fips_provider_in_a_fips_build() -> None:
    """A FIPS build computes botocore's SigV4 HMACs in the FIPS provider from the first AWS requests startup signs,
    before the config is read: the config bucket fetch, the KMS decrypt of environment variables, and the RDS IAM
    token."""
    if fips_build():
        compute_sigv4_hmac_in_fips_provider(True)
