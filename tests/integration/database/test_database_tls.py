import asyncio
import datetime
import ssl
import struct
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Final, Literal, TypeAlias
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlencode, urlsplit, urlunsplit

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import pkcs12
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from integration._support.async_server import LoopbackServer, close_writer
from integration._support.client import Gateway, object_value, string_value
from integration._support.database import read_rows, scratch_database
from integration._support.ports import allocate_port
from integration._support.process import owned_proxy_process, refused_boot_log
from litellm_proxy_extras.migration_lock import PRISMA_ADVISORY_LOCK_KEY, prisma_migration_lock
from litellm_proxy_extras.utils import ProxyExtrasDBManager

from litellm.proxy.db.db_url_settings import translate_libpq_ssl_params
from litellm.repositories.database import Database
from litellm.rust_bridge._rust import RustDatabaseFailure

pytestmark: Final = pytest.mark.timeout(300)

SSL_REQUEST: Final = struct.pack("!II", 8, 80877103)
TRAILING_DOT_DIAGNOSIS: Final = "The server certificate names the host with a trailing dot"
RUST_POOL_REFUSED: Final = "Rust database pool cannot reach the database"
SCRATCH_ONLY: Final = ("DATABASE_URL_READ_REPLICA",)
CONFIG: Final = "model_list: []\ngeneral_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n"

Certificate: TypeAlias = Literal["named localhost", "named localhost.", "named another host", "from another authority"]
Mode: TypeAlias = Literal["require", "verify-ca", "verify-full", "prisma strict"]
Ciphers: TypeAlias = Literal["modern", "legacy"]
RustPoolOutcome: TypeAlias = Literal["connects", "refuses", "refuses and names the trailing dot"]

OPENSSL_ONLY_ON_LINUX: Final = pytest.mark.skipif(
    sys.platform != "linux",
    reason="Prisma's engine verifies certificates with OpenSSL only on Linux, which is where the proxy ships",
)


@dataclass(frozen=True, slots=True)
class Authority:
    certificate: x509.Certificate
    key: rsa.RSAPrivateKey
    path: Path


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _signed(
    subject: str,
    key: rsa.RSAPrivateKey,
    issuer: x509.Name,
    issuer_key: rsa.RSAPrivateKey,
    *extensions: x509.ExtensionType,
) -> x509.Certificate:
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    unsigned: Final = (
        x509.CertificateBuilder()
        .subject_name(_name(subject))
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
    )
    return reduce(
        lambda builder, extension: builder.add_extension(extension, critical=False), extensions, unsigned
    ).sign(issuer_key, hashes.SHA256())


def _authority(directory: Path, label: str) -> Authority:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    certificate: Final = _signed(label, key, _name(label), key, x509.BasicConstraints(ca=True, path_length=None))
    path: Final = directory / f"{label}.pem"
    path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return Authority(certificate, key, path)


def _server_context(
    directory: Path, authority: Authority, dns_name: str, ciphers: Ciphers, client_authority: Authority | None = None
) -> ssl.SSLContext:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    certificate: Final = _signed(
        "integration database",
        key,
        authority.certificate.subject,
        authority.key,
        x509.SubjectAlternativeName([x509.DNSName(dns_name)]),
        x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
    )
    chain: Final = directory / "server.pem"
    chain.write_bytes(
        certificate.public_bytes(serialization.Encoding.PEM)
        + key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(chain)
    if ciphers == "legacy":
        context.maximum_version = ssl.TLSVersion.TLSv1_2
        context.set_ciphers("AES256-SHA256")
    if client_authority is not None:
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(client_authority.path)
    return context


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    with suppress(ConnectionError, OSError):
        while chunk := await reader.read(65536):
            writer.write(chunk)
            await writer.drain()
    await close_writer(writer)


class TlsDatabaseFront:
    def __init__(self, upstream: tuple[str, int], context: ssl.SSLContext) -> None:
        self.port: Final = allocate_port()
        self._upstream: Final = upstream
        self._context: Final = context
        self._server: Final = LoopbackServer(self.port, self._serve)

    def start(self) -> None:
        self._server.start()

    def stop(self) -> None:
        self._server.stop()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with suppress(ssl.SSLError, ConnectionError, OSError, asyncio.IncompleteReadError):
            if await reader.readexactly(len(SSL_REQUEST)) != SSL_REQUEST:
                return
            writer.write(b"S")
            await writer.drain()
            await writer.start_tls(self._context)
            upstream_reader, upstream_writer = await asyncio.open_connection(*self._upstream)
            await asyncio.gather(_pump(reader, upstream_writer), _pump(upstream_reader, writer))


def _certificate_dns_name(certificate: Certificate) -> str:
    return {
        "named localhost": "localhost",
        "named localhost.": "localhost.",
        "named another host": "another-host.test",
        "from another authority": "localhost",
    }[certificate]


def _tls_parameters(mode: Mode, trusted: Path) -> dict[str, str]:
    return {
        "require": {"sslmode": "require"},
        "verify-ca": {"sslmode": "verify-ca", "sslrootcert": str(trusted)},
        "verify-full": {"sslmode": "verify-full", "sslrootcert": str(trusted)},
        "prisma strict": {"sslmode": "require", "sslcert": str(trusted), "sslaccept": "strict"},
    }[mode]


@contextmanager
def _database_behind_tls(
    directory: Path, certificate: Certificate, mode: Mode, ciphers: Ciphers = "modern"
) -> Iterator[tuple[str, str]]:
    trusted: Final = _authority(directory, "trusted-authority")
    signer: Final = _authority(directory, "another-authority") if certificate == "from another authority" else trusted
    dns_name: Final = _certificate_dns_name(certificate)
    dialed: Final = "localhost." if certificate == "named localhost." else "localhost"
    with scratch_database("tls") as database_url:
        plain: Final = urlsplit(database_url)
        assert plain.hostname is not None and plain.port is not None
        front: Final = TlsDatabaseFront(
            (plain.hostname, plain.port), _server_context(directory, signer, dns_name, ciphers)
        )
        front.start()
        try:
            netloc: Final = f"{plain.netloc.rsplit('@', 1)[0]}@{dialed}:{front.port}"
            query: Final = urlencode(
                {**_tls_parameters(mode, trusted.path), "pool_timeout": "10", "connect_timeout": "10"}
            )
            yield database_url, urlunsplit(plain._replace(netloc=netloc, query=query))
        finally:
            front.stop()


async def _prisma_connects(url: str) -> bool:
    from prisma import Prisma
    from prisma.errors import PrismaError

    client: Final = Prisma(datasource={"url": url})
    try:
        await client.connect()
        await client.query_raw("SELECT 1")
    except PrismaError:
        return False
    finally:
        if client.is_connected():
            await client.disconnect()
    return True


async def _rust_pool(url: str) -> RustPoolOutcome:
    database: Final = await Database.open(
        MagicMock(aclose=AsyncMock()), url, None, writer_connections=1, reader_connections=0
    )
    try:
        assert database.native is not None
        await database.native.health_check()
    except RustDatabaseFailure as failure:
        return "refuses and names the trailing dot" if TRAILING_DOT_DIAGNOSIS in str(failure) else "refuses"
    finally:
        await database.aclose()
    return "connects"


# Prisma's column is OpenSSL's behavior and the Rust column is rustls-webpki's, both measured 2026-12-05.
# OpenSSL matches a certificate name ending in a dot when the host is dialed with that dot, and rustls-webpki
# never matches one (RFC 5280 4.2.1.6 says a certificate should not carry it). rustls offers no CBC or RSA
# key exchange suite. Prisma has no authority-only mode, so `verify-ca` checks the name on its side.
@pytest.mark.parametrize(
    ("certificate", "mode", "ciphers", "prisma_connects", "rust_outcome"),
    [
        pytest.param("named localhost", "require", "modern", True, "connects", id="require"),
        pytest.param("named localhost", "verify-ca", "modern", True, "connects", id="verify-ca"),
        pytest.param("named localhost", "verify-full", "modern", True, "connects", id="verify-full"),
        pytest.param("named localhost", "prisma strict", "modern", True, "connects", id="prisma strict"),
        pytest.param("named another host", "require", "modern", True, "connects", id="require ignores the name"),
        pytest.param("named another host", "verify-full", "modern", False, "refuses", id="verify-full, another host"),
        pytest.param("named another host", "verify-ca", "modern", False, "connects", id="verify-ca, another host"),
        pytest.param(
            "from another authority", "verify-ca", "modern", False, "refuses", id="verify-ca, another authority"
        ),
        pytest.param(
            "named localhost.",
            "verify-ca",
            "modern",
            True,
            "connects",
            id="verify-ca, trailing dot",
            marks=OPENSSL_ONLY_ON_LINUX,
        ),
        pytest.param(
            "named localhost.",
            "verify-full",
            "modern",
            True,
            "refuses and names the trailing dot",
            id="verify-full, trailing dot",
            marks=OPENSSL_ONLY_ON_LINUX,
        ),
        pytest.param(
            "named localhost.",
            "prisma strict",
            "modern",
            True,
            "refuses and names the trailing dot",
            id="prisma strict, trailing dot",
            marks=OPENSSL_ONLY_ON_LINUX,
        ),
        pytest.param("named localhost", "require", "legacy", True, "refuses", id="require, legacy cipher"),
    ],
)
@pytest.mark.asyncio
async def test_prisma_and_the_rust_pool_judge_a_tls_database_the_documented_way(
    tmp_path: Path,
    certificate: Certificate,
    mode: Mode,
    ciphers: Ciphers,
    prisma_connects: bool,
    rust_outcome: RustPoolOutcome,
) -> None:
    with _database_behind_tls(tmp_path, certificate, mode, ciphers) as (_, configured):
        url: Final = translate_libpq_ssl_params(configured)

        assert (await _prisma_connects(url), await _rust_pool(url)) == (prisma_connects, rust_outcome)


@OPENSSL_ONLY_ON_LINUX
@pytest.mark.parametrize("mode", ["verify-full", "prisma strict"])
def test_proxy_refuses_to_boot_on_a_trailing_dot_certificate_and_names_the_cause(
    gateway: Gateway, tmp_path: Path, mode: Mode
) -> None:
    config: Final = tmp_path / "config.yaml"
    config.write_text(CONFIG)
    with _database_behind_tls(tmp_path, "named localhost.", mode) as (_, configured):
        log: Final = refused_boot_log(gateway, tmp_path, {"DATABASE_URL": configured}, config=config)

    assert RUST_POOL_REFUSED in log
    assert TRAILING_DOT_DIAGNOSIS in log


@OPENSSL_ONLY_ON_LINUX
def test_proxy_serves_a_stored_key_on_a_trailing_dot_certificate_under_verify_ca(
    gateway: Gateway, tmp_path: Path
) -> None:
    config: Final = tmp_path / "config.yaml"
    config.write_text(CONFIG)
    with (
        _database_behind_tls(tmp_path, "named localhost.", "verify-ca") as (database_url, configured),
        owned_proxy_process(
            gateway, tmp_path, {"DATABASE_URL": configured}, config=config, remove_environment=SCRATCH_ONLY
        ) as owned,
    ):
        assert object_value(owned.gateway.get("/health/readiness"))["db"] == "connected"
        key: Final = string_value(owned.gateway.post("/key/generate", {})["key"])
        assert owned.gateway.request("GET", "/key/info", key=key).status_code == 200
        connected: Final = read_rows(
            "SELECT DISTINCT application_name FROM pg_stat_activity"
            " WHERE datname = current_database() AND application_name LIKE 'litellm-%%' ORDER BY 1",
            (),
            database_url=database_url,
        )

    assert connected == [{"application_name": "litellm-native"}, {"application_name": "litellm-prisma"}]


def test_the_migration_lock_presents_prismas_sslidentity_to_a_database_that_requires_a_client_certificate(
    tmp_path: Path,
) -> None:
    authority: Final = _authority(tmp_path, "trusted-authority")
    client_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    client_certificate: Final = _signed(
        "llm",
        client_key,
        authority.certificate.subject,
        authority.key,
        x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]),
    )
    identity: Final = tmp_path / "client.p12"
    identity.write_bytes(
        pkcs12.serialize_key_and_certificates(
            b"llm",
            client_key,
            client_certificate,
            [authority.certificate],
            serialization.BestAvailableEncryption(b"p12-pass"),
        )
    )
    with scratch_database("tls") as database_url:
        plain: Final = urlsplit(database_url)
        assert plain.hostname is not None and plain.port is not None
        front: Final = TlsDatabaseFront(
            (plain.hostname, plain.port),
            _server_context(tmp_path, authority, "localhost", "modern", client_authority=authority),
        )
        front.start()
        try:
            query: Final = urlencode(
                {"sslmode": "require", "sslidentity": str(identity), "sslpassword": "p12-pass", "connect_timeout": "10"}
            )
            prisma_url: Final = urlunsplit(
                plain._replace(netloc=f"{plain.netloc.rsplit('@', 1)[0]}@localhost:{front.port}", query=query)
            )
            with prisma_migration_lock(ProxyExtrasDBManager._strip_prisma_query_params(prisma_url)):
                held: Final = read_rows(
                    "SELECT (classid::bigint << 32) | objid::bigint AS key FROM pg_locks"
                    " WHERE locktype = 'advisory' AND granted AND database ="
                    " (SELECT oid FROM pg_database WHERE datname = current_database())",
                    (),
                    database_url=database_url,
                )
        finally:
            front.stop()

    assert {"key": PRISMA_ADVISORY_LOCK_KEY} in held
