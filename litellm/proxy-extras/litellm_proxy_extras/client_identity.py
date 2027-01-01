import atexit
import functools
import os
import shutil
import ssl
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from litellm_proxy_extras._logging import logger

_CONVERSION_LOCK: Final = threading.Lock()
_SHM_THEN_TEMP_DIR: Final[tuple[str | None, ...]] = ("/dev/shm", None)


@dataclass(frozen=True, slots=True)
class _PemIdentity:
    cert_path: str
    key_path: str
    key_passphrase: str = field(repr=False)


def with_client_identity(
    prisma_pairs: tuple[tuple[str, str], ...],
    libpq_pairs: tuple[tuple[str, str], ...],
    in_memory: bool = True,
    folders: tuple[str | None, ...] = _SHM_THEN_TEMP_DIR,
) -> tuple[tuple[str, str], ...]:
    """``libpq_pairs`` presenting the client certificate Prisma presents for ``sslidentity``.
    libpq cannot read PKCS#12, so the identity is converted to PEM once per process and held in
    in-memory files libpq opens through ``/proc/self/fd`` on Linux, else written to the first of
    ``folders`` that takes it, ``None`` being the temp directory, and removed at exit. The key is
    encrypted with a random passphrase that only this process's ``sslpassword`` carries. A URL that
    already carries libpq's own ``sslkey`` keeps that client certificate."""
    params: Final = dict(prisma_pairs)
    identity_path: Final = params.get("sslidentity")
    if identity_path is None or params.get("sslmode") == "disable" or "sslkey" in dict(libpq_pairs):
        return libpq_pairs
    with _CONVERSION_LOCK:
        pem: Final = _pem_identity(identity_path, params.get("sslpassword"), in_memory, folders)
    if pem is None:
        return libpq_pairs
    rest: Final = tuple((k, v) for k, v in libpq_pairs if k not in ("sslcert", "sslkey", "sslpassword"))
    return rest + (("sslcert", pem.cert_path), ("sslkey", pem.key_path), ("sslpassword", pem.key_passphrase))


@functools.cache
def _pem_identity(
    identity_path: str, password: str | None, in_memory: bool, folders: tuple[str | None, ...]
) -> _PemIdentity | None:
    converted: Final = _convert(identity_path, password, in_memory, folders)
    if isinstance(converted, _PemIdentity):
        return converted
    logger.warning(
        "Could not use the sslidentity client certificate at %s (%s), so migration connections will not present it",
        identity_path,
        converted,
    )
    return None


def _convert(
    identity_path: str, password: str | None, in_memory: bool, folders: tuple[str | None, ...]
) -> _PemIdentity | str:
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
        key_passphrase: Final = ssl.RAND_bytes(32).hex()
        cert_pem: Final = b"".join(c.public_bytes(Encoding.PEM) for c in (cert, *chain))
        key_pem: Final = key.private_bytes(
            Encoding.PEM, PrivateFormat.PKCS8, BestAvailableEncryption(key_passphrase.encode())
        )
        paths: Final = (_memory_files(cert_pem, key_pem) if in_memory else None) or _folder_files(
            folders, cert_pem, key_pem
        )
    except (OSError, ValueError, UnsupportedAlgorithm) as exc:
        return f"{type(exc).__name__}: {exc}"
    if paths is None:
        return "no in-memory file, /dev/shm, or temp directory could hold it as PEM files"
    return _PemIdentity(cert_path=paths[0], key_path=paths[1], key_passphrase=key_passphrase)


def _memory_files(cert_pem: bytes, key_pem: bytes) -> tuple[str, str] | None:
    if sys.platform != "linux" or not hasattr(os, "memfd_create") or not Path("/proc/self/fd").is_dir():
        return None
    try:
        return _memory_file(cert_pem), _memory_file(key_pem)
    except OSError:
        return None


def _memory_file(data: bytes) -> str:
    fd: Final = os.memfd_create("litellm-sslidentity")
    os.fchmod(fd, 0o600)
    with open(fd, "wb", closefd=False) as file:
        file.write(data)
    return f"/proc/self/fd/{fd}"


def _folder_files(folders: tuple[str | None, ...], cert_pem: bytes, key_pem: bytes) -> tuple[str, str] | None:
    directory: Final = _private_directory(folders)
    if directory is None:
        return None
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    return str(_write_private(directory / "client.crt", cert_pem)), str(
        _write_private(directory / "client.key", key_pem)
    )


def _private_directory(folders: tuple[str | None, ...]) -> Path | None:
    for folder in folders:
        try:
            return Path(tempfile.mkdtemp(prefix="litellm-sslidentity-", dir=folder))
        except OSError:
            continue
    return None


def _write_private(path: Path, data: bytes) -> Path:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(data)
    return path
