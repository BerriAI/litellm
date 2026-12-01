from __future__ import annotations

import os
import secrets
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit


class ClientIdentityError(ValueError):
    pass


LIBPQ_URL_PARAMS: Final = frozenset(
    {
        "host",
        "hostaddr",
        "port",
        "sslmode",
        "sslcert",
        "sslkey",
        "sslrootcert",
        "sslpassword",
        "application_name",
        "connect_timeout",
        "client_encoding",
        "options",
        "service",
        "channel_binding",
        "require_auth",
        "gssencmode",
        "krbsrvname",
        "target_session_attrs",
    }
)


def strip_prisma_query_params(url: str) -> str:
    from pydantic_core import Url

    parsed: Final = urlsplit(url)
    netloc: Final = parsed.netloc
    userinfo, separator, hostport = netloc.rpartition("@")
    user, password_separator, password = userinfo.partition(":")
    canonical_userinfo: Final = quote(unquote(user), safe="") + (
        password_separator + quote(unquote(password), safe="") if password_separator else ""
    )
    canonical_netloc: Final = f"{canonical_userinfo}{separator}{hostport}" if separator else netloc
    # Prisma takes the first serialized URL path segment as the physical database name.
    # libpq unescapes that name, so a literal percent escape needs another quoting pass.
    serialized: Final = Url("postgresql://host" + parsed.path + ("?" if parsed.query else "")).path
    database: Final = "postgres" if serialized is None else serialized.removeprefix("/").partition("/")[0]
    canonical_path: Final = "/" + quote(database, safe="")
    pairs: Final = tuple(parse_qsl(parsed.query))
    kept: Final = tuple((k, v) for k, v in pairs if k in LIBPQ_URL_PARAMS)
    sslaccept: Final = next((v for k, v in pairs if k == "sslaccept"), None)
    libpq_pairs: Final = _libpq_tls_params(kept, sslaccept)
    return urlunsplit(
        parsed._replace(netloc=canonical_netloc, path=canonical_path, query=urlencode(libpq_pairs, quote_via=quote))
    )


def _strict_default_root_cert() -> str | None:
    import ssl

    if os.getenv("PGSSLROOTCERT"):
        return None
    user_root: Final = (
        os.path.expandvars(r"%APPDATA%\postgresql\root.crt")
        if os.name == "nt"
        else os.path.expanduser("~/.postgresql/root.crt")
    )
    if os.path.isabs(user_root) and os.path.isfile(user_root):
        return user_root
    try:
        from psycopg import pq
    except ImportError:
        return None
    return "system" if pq.version() >= 160000 else ssl.get_default_verify_paths().cafile


def _schema_file(path: str) -> Path:
    return Path(os.getenv("LITELLM_MIGRATION_DIR") or Path(__file__).parent) / path


def _libpq_tls_params(pairs: tuple[tuple[str, str], ...], sslaccept: str | None) -> tuple[tuple[str, str], ...]:
    """Prisma's sslcert is a CA. With a client key it is a libpq client certificate."""
    params: Final = dict(pairs)
    prisma_ca: Final = params.get("sslcert") if "sslkey" not in params else None
    kept: Final = tuple((k, v) for k, v in pairs if k != "sslcert" or prisma_ca is None)
    if sslaccept in (None, "accept_invalid_certs") or params.get("sslmode") == "disable":
        return kept
    verified: Final = tuple((k, v) for k, v in kept if k != "sslmode") + (("sslmode", "verify-full"),)
    if "sslrootcert" in params:
        return verified
    if prisma_ca == "system":
        return verified + (("sslrootcert", "system"),)
    root: Final = str(_schema_file(prisma_ca)) if prisma_ca else _strict_default_root_cert()
    return verified + (("sslrootcert", root),) if root else verified


def _identity_pem(path: Path, password: str | None, key_password: str) -> tuple[bytes, bytes]:
    from cryptography.hazmat.primitives.serialization import BestAvailableEncryption, Encoding, PrivateFormat, pkcs12

    key, certificate, chain = pkcs12.load_key_and_certificates(
        path.read_bytes(), password.encode() if password else None
    )
    if key is None or certificate is None:
        raise ValueError(f"sslidentity {str(path)!r} must hold a client certificate and its private key")
    certificates: Final = b"".join(cert.public_bytes(Encoding.PEM) for cert in (certificate, *chain))
    return certificates, key.private_bytes(
        Encoding.PEM, PrivateFormat.PKCS8, BestAvailableEncryption(key_password.encode())
    )


def _write_pem(directory: str, data: bytes) -> str:
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".pem", delete=False) as pem:
        pem.write(data)
        return pem.name


@contextmanager
def libpq_url(url: str) -> Iterator[str]:
    cleaned: Final = strip_prisma_query_params(url)
    params: Final = dict(parse_qsl(urlsplit(url).query))
    identity: Final = params.get("sslidentity")
    if not identity or params.get("sslmode") == "disable":
        yield cleaned
        return

    from cryptography.exceptions import UnsupportedAlgorithm

    key_password: Final = secrets.token_hex(32)
    try:
        certificate, key = _identity_pem(_schema_file(identity), params.get("sslpassword"), key_password)
        pem_dir: Final = tempfile.TemporaryDirectory(prefix="litellm-migration-")
    except (OSError, ValueError, UnsupportedAlgorithm) as exc:
        raise ClientIdentityError(f"Unable to load the PostgreSQL client identity: {exc}") from None

    with pem_dir as directory:
        try:
            cert_path: Final = _write_pem(directory, certificate)
            key_path: Final = _write_pem(directory, key)
        except OSError as exc:
            raise ClientIdentityError(f"Unable to prepare the PostgreSQL client identity: {exc}") from None
        parsed: Final = urlsplit(cleaned)
        kept: Final = tuple((k, v) for k, v in parse_qsl(parsed.query) if k not in ("sslcert", "sslkey", "sslpassword"))
        client: Final = (("sslcert", cert_path), ("sslkey", key_path), ("sslpassword", key_password))
        yield urlunsplit(parsed._replace(query=urlencode(kept + client, quote_via=quote)))
