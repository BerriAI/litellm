import asyncio
import datetime
import ssl
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import aiohttp
import pytest
import pytest_asyncio
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_ssl_configuration
from litellm.proxy._experimental.mcp_server.oauth_utils import post_mcp_oauth_endpoint

pytestmark = pytest.mark.skipif(sys.version_info < (3, 11), reason="the stub proxy needs StreamWriter.start_tls")

HOSTNAME: Final = "idp.example.test"
PINNED_IP: Final = "127.0.0.1"
UNREACHABLE_IP: Final = "192.0.2.10"
_PROXY_ENV: Final = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


def _write_cert(directory: Path, name: str) -> tuple[Path, Path]:
    """Self-signed cert valid for `name` only (no IP SAN), so a TLS check against the IP fails."""
    key: Final = ec.generate_private_key(ec.SECP256R1())
    subject: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    cert: Final = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path: Final = directory / f"{name}.crt"
    key_path: Final = directory / f"{name}.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return cert_path, key_path


@dataclass
class _Stub:
    """127.0.0.1 HTTP stub: answers requests, plays a CONNECT proxy that terminates the tunnel's TLS itself."""

    tls_context: ssl.SSLContext
    requests: list[tuple[str, str]] = field(default_factory=list)
    sni: list[str | None] = field(default_factory=list)
    tls: list[tuple[str | None, bool]] = field(default_factory=list)
    port: int = 0

    async def _read_request(self, reader: asyncio.StreamReader) -> None:
        head: Final = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
        headers: Final = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in head[1:] if h)}
        await reader.readexactly(int(headers.get("content-length", "0")))
        self.requests.append((head[0], headers.get("host", "")))

    def _record_tls(self, writer: asyncio.StreamWriter) -> None:
        ssl_object: Final = writer.get_extra_info("ssl_object")
        if ssl_object is not None:
            self.tls.append((ssl_object.selected_alpn_protocol(), bool(ssl_object.getpeercert())))

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._record_tls(writer)
        await self._read_request(reader)
        if self.requests[-1][0].startswith(f"CONNECT {UNREACHABLE_IP}:"):
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        if self.requests[-1][0].startswith("CONNECT "):
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
            await writer.start_tls(self.tls_context)
            self._record_tls(writer)
            await self._read_request(reader)
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
        )
        await writer.drain()
        writer.close()


@pytest.fixture
def certs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, Path]:
    """(server cert, server key, client cert, client cert+key pem)."""
    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    for name in ("DISABLE_AIOHTTP_TRANSPORT", "DISABLE_AIOHTTP_TRUST_ENV", "SSL_VERIFY", "SSL_CERTIFICATE"):
        monkeypatch.delenv(name, raising=False)
    server_cert, server_key = _write_cert(tmp_path, HOSTNAME)
    client_cert, client_key = _write_cert(tmp_path, "client.example.test")
    client_pem: Final = tmp_path / "client.pem"
    client_pem.write_bytes(client_cert.read_bytes() + client_key.read_bytes())
    monkeypatch.setenv("SSL_CERT_FILE", str(server_cert))
    return server_cert, server_key, client_cert, client_pem


async def _start(stub: _Stub, *, tls: bool) -> asyncio.Server:
    server: Final = await asyncio.start_server(stub._handle, "127.0.0.1", 0, ssl=stub.tls_context if tls else None)
    stub.port = server.sockets[0].getsockname()[1]
    return server


def _server_context(cert: Path, key: Path, client_ca: Path | None, stub_sni: list[str | None]) -> ssl.SSLContext:
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    context.set_alpn_protocols(["h2", "http/1.1"])

    def _record_sni(_sock: ssl.SSLObject, name: str | None, _ctx: ssl.SSLContext) -> None:
        stub_sni.append(name)

    context.sni_callback = _record_sni
    if client_ca is not None:
        context.verify_mode = ssl.CERT_OPTIONAL
        context.load_verify_locations(client_ca)
    return context


@pytest_asyncio.fixture(loop_scope="function")
async def stubs(certs: tuple[Path, Path, Path, Path]) -> AsyncIterator[tuple[_Stub, _Stub, _Stub]]:
    """(proxy, plain http origin, tls origin), every one on 127.0.0.1."""
    server_cert, server_key, client_cert, _ = certs
    made: Final[list[_Stub]] = []
    servers: Final[list[asyncio.Server]] = []
    for tls in (False, False, True):
        sni: list[str | None] = []
        stub = _Stub(tls_context=_server_context(server_cert, server_key, client_cert, sni), sni=sni)
        servers.append(await _start(stub, tls=tls))
        made.append(stub)
    yield made[0], made[1], made[2]
    for server in servers:
        server.close()


# Plain http keeps the hostname in the absolute target, as main does; the proxy rebuilds Host from it.
_PROXIED_HTTP_POST: Final = [("POST http://{host}/token HTTP/1.1", "{host}")]
_DIRECT_POST: Final = [("POST /token HTTP/1.1", "{host}")]


@pytest.mark.parametrize(
    ("env", "scheme", "pinned_ips", "expected_proxy", "expected_origin"),
    [
        pytest.param({"HTTP_PROXY": "{proxy}"}, "http", (PINNED_IP,), _PROXIED_HTTP_POST, [], id="http_proxy"),
        pytest.param({"ALL_PROXY": "{proxy}"}, "http", (PINNED_IP,), _PROXIED_HTTP_POST, [], id="all_proxy"),
        pytest.param(
            {"HTTP_PROXY": "{proxy}", "NO_PROXY": HOSTNAME}, "http", (PINNED_IP,), [], _DIRECT_POST, id="no_proxy_match"
        ),
        pytest.param(
            {"HTTP_PROXY": "{proxy}", "NO_PROXY": "other.example.test"},
            "http",
            (PINNED_IP,),
            _PROXIED_HTTP_POST,
            [],
            id="no_proxy_other_host",
        ),
        pytest.param(
            {"HTTP_PROXY": "{proxy}", "DISABLE_AIOHTTP_TRANSPORT": "True"},
            "http",
            (PINNED_IP,),
            _PROXIED_HTTP_POST,
            [],
            id="httpx_transport",
        ),
        pytest.param(
            {"HTTPS_PROXY": "{proxy}"},
            "https",
            (PINNED_IP,),
            [("CONNECT 127.0.0.1:{port} HTTP/1.1", "127.0.0.1:{port}"), *_DIRECT_POST],
            [],
            id="https_proxy",
        ),
        pytest.param(
            {"HTTPS_PROXY": "{proxy}"},
            "https",
            ("::1",),
            [("CONNECT [::1]:{port} HTTP/1.1", "[::1]:{port}"), *_DIRECT_POST],
            [],
            id="https_proxy_ipv6",
        ),
        pytest.param(
            {"HTTPS_PROXY": "{proxy}"},
            "https",
            (UNREACHABLE_IP, PINNED_IP),
            [
                (f"CONNECT {UNREACHABLE_IP}:{{port}} HTTP/1.1", f"{UNREACHABLE_IP}:{{port}}"),
                ("CONNECT 127.0.0.1:{port} HTTP/1.1", "127.0.0.1:{port}"),
                *_DIRECT_POST,
            ],
            [],
            id="https_proxy_next_ip_after_refused_tunnel",
        ),
    ],
)
async def test_pinned_post_through_env_proxy(
    env: dict[str, str],
    scheme: str,
    pinned_ips: tuple[str, ...],
    expected_proxy: list[tuple[str, str]],
    expected_origin: list[tuple[str, str]],
    stubs: tuple[_Stub, _Stub, _Stub],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy, http_origin, tls_origin = stubs
    origin: Final = tls_origin if scheme == "https" else http_origin
    for name, value in env.items():
        monkeypatch.setenv(name, value.format(proxy=f"http://127.0.0.1:{proxy.port}"))

    response: Final = await post_mcp_oauth_endpoint(
        AsyncHTTPHandler(timeout=5),
        f"{scheme}://{HOSTNAME}:{origin.port}/token",
        pinned_ips=pinned_ips,
        data={"grant_type": "client_credentials"},
    )

    def _fill(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
        host: Final = f"{HOSTNAME}:{origin.port}"
        return [
            (line.format(port=origin.port, host=host), header.format(port=origin.port, host=host))
            for line, header in rows
        ]

    assert response.status_code == 200
    assert (proxy.requests, origin.requests) == (_fill(expected_proxy), _fill(expected_origin))
    assert proxy.sni == ([HOSTNAME] if scheme == "https" else [])


async def _probe_alpn_and_client_cert(origin: _Stub) -> tuple[str | None, bool]:
    async with aiohttp.ClientSession() as session:
        async with session.get(
            f"https://127.0.0.1:{origin.port}/probe", ssl=get_ssl_configuration(), server_hostname=HOSTNAME
        ) as resp:
            assert resp.status == 200
    return origin.tls[-1]


@pytest.mark.parametrize("via_https_proxy", [False, True], ids=["direct", "https_proxy"])
async def test_pinned_post_leaves_shared_ssl_context_unchanged(
    via_https_proxy: bool,
    certs: tuple[Path, Path, Path, Path],
    stubs: tuple[_Stub, _Stub, _Stub],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy, _, tls_origin = stubs
    monkeypatch.setenv("SSL_CERTIFICATE", str(certs[3]))
    if via_https_proxy:
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{proxy.port}")
    shared: Final = get_ssl_configuration()
    before: Final = await _probe_alpn_and_client_cert(tls_origin)

    response: Final = await post_mcp_oauth_endpoint(
        AsyncHTTPHandler(timeout=5),
        f"https://{HOSTNAME}:{tls_origin.port}/token",
        pinned_ips=(PINNED_IP,),
        data={"grant_type": "client_credentials"},
    )

    assert response.status_code == 200
    assert (proxy if via_https_proxy else tls_origin).tls[-1] == ("http/1.1", True)
    assert get_ssl_configuration() is shared
    assert before == (None, False)
    assert await _probe_alpn_and_client_cert(tls_origin) == before
