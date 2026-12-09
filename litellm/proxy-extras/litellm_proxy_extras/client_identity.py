import atexit
import functools
import os
import secrets
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from litellm_proxy_extras._logging import logger

_CONVERSION_LOCK: Final = threading.Lock()


@dataclass(frozen=True, slots=True)
class _PemIdentity:
    cert_path: str
    key_path: str
    key_passphrase: str = field(repr=False)


def with_client_identity(
    prisma_pairs: tuple[tuple[str, str], ...], libpq_pairs: tuple[tuple[str, str], ...]
) -> tuple[tuple[str, str], ...]:
    """``libpq_pairs`` presenting the client certificate Prisma presents for ``sslidentity``.
    libpq cannot read PKCS#12, so the identity is written once per process as PEM files
    and replaces any libpq ``sslcert``/``sslkey`` pair. The key is encrypted with a random
    passphrase that only this process's ``sslpassword`` carries, so no copy on disk is usable alone."""
    params: Final = dict(prisma_pairs)
    identity_path: Final = params.get("sslidentity")
    if identity_path is None or params.get("sslmode") == "disable":
        return libpq_pairs
    with _CONVERSION_LOCK:
        pem: Final = _pem_identity(identity_path, params.get("sslpassword"))
    if pem is None:
        return libpq_pairs
    rest: Final = tuple((k, v) for k, v in libpq_pairs if k not in ("sslcert", "sslkey", "sslpassword"))
    return rest + (("sslcert", pem.cert_path), ("sslkey", pem.key_path), ("sslpassword", pem.key_passphrase))


@functools.cache
def _pem_identity(identity_path: str, password: str | None) -> _PemIdentity | None:
    converted: Final = _convert(identity_path, password)
    if isinstance(converted, _PemIdentity):
        return converted
    logger.warning(
        "Could not use the sslidentity client certificate at %s (%s), so migration connections will not present it",
        identity_path,
        converted,
    )
    return None


def _convert(identity_path: str, password: str | None) -> _PemIdentity | str:
    try:
        from cryptography.exceptions import UnsupportedAlgorithm
        from cryptography.hazmat.primitives.serialization import (
            BestAvailableEncryption,
            Encoding,
            PrivateFormat,
            pkcs12,
        )
    except ImportError:
        return "cryptography could not be imported"
    try:
        key, cert, chain = pkcs12.load_key_and_certificates(
            Path(identity_path).read_bytes(), None if password is None else password.encode()
        )
        if key is None or cert is None:
            return "the file holds no client certificate and private key"
        key_passphrase: Final = secrets.token_urlsafe(32)
        directory: Final = Path(tempfile.mkdtemp(prefix="litellm-sslidentity-"))
        atexit.register(shutil.rmtree, directory, ignore_errors=True)
        cert_path: Final = _write_private(
            directory / "client.crt", b"".join(c.public_bytes(Encoding.PEM) for c in (cert, *chain))
        )
        key_path: Final = _write_private(
            directory / "client.key",
            key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, BestAvailableEncryption(key_passphrase.encode())),
        )
    except (OSError, ValueError, UnsupportedAlgorithm) as exc:
        return type(exc).__name__
    return _PemIdentity(cert_path=str(cert_path), key_path=str(key_path), key_passphrase=key_passphrase)


def _write_private(path: Path, data: bytes) -> Path:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(data)
    return path
