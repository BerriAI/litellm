import asyncio
import datetime
import ipaddress
import socket
import ssl
import threading
from pathlib import Path
from typing import Final

import aiohttp
import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport


def _create_self_signed_cert(cert_dir: Path) -> tuple[Path, Path]:
    key: Final = ec.generate_private_key(ec.SECP256R1())
    subject: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    cert: Final = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path: Final = cert_dir / "cert.pem"
    key_path: Final = cert_dir / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


@pytest.fixture(scope="session")
def _tls_certs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return _create_self_signed_cert(tmp_path_factory.mktemp("tls_certs"))


@pytest.mark.asyncio
async def test_cancelled_non_streaming_tls_request_aborts_transport(
    _tls_certs: tuple[Path, Path],
) -> None:
    """Cancelling an in-flight non-streaming TLS request before headers arrive must abort
    the underlying transport instead of waiting for a 30s TLS close_notify handshake."""
    cert_path, key_path = _tls_certs
    server_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ssl.load_cert_chain(str(cert_path), str(key_path))
    client_ssl = ssl.create_default_context(cafile=str(cert_path))

    got_request = threading.Event()
    stop_server = threading.Event()

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(1)
    port: Final = server_sock.getsockname()[1]

    def _serve() -> None:
        conn, _ = server_sock.accept()
        tls_conn = server_ssl.wrap_socket(conn, server_side=True)
        try:
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = tls_conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
            got_request.set()
            # Hold the TLS connection open without sending response headers or close_notify,
            # simulating a reverse proxy waiting on a slow backend.
            stop_server.wait(timeout=10.0)
        finally:
            tls_conn.close()
            server_sock.close()

    server_thread = threading.Thread(target=_serve, daemon=True)
    server_thread.start()

    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=client_ssl))
    transport = LiteLLMAiohttpTransport(client=session, ssl_verify=client_ssl, owns_session=True)
    try:
        request = httpx.Request(
            "POST",
            f"https://127.0.0.1:{port}/v1/chat/completions",
            json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
        )
        task = asyncio.create_task(transport.handle_async_request(request))
        while not got_request.is_set():
            await asyncio.sleep(0.01)

        connector = session.connector
        assert connector is not None
        protocol = next(iter(connector._acquired))
        ssl_transport = protocol.transport
        assert ssl_transport is not None
        underlying_transport = ssl_transport._ssl_protocol._transport  # type: ignore[attr-defined]

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.sleep(0.05)
        assert underlying_transport.is_closing() is True
    finally:
        stop_server.set()
        await transport.aclose()
        server_thread.join(timeout=2.0)


@pytest.mark.asyncio
async def test_concurrent_request_not_aborted_when_sibling_cancelled(
    _tls_certs: tuple[Path, Path],
) -> None:
    """Aborting a cancelled request on a shared session must not affect other in-flight requests."""
    cert_path, key_path = _tls_certs
    server_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ssl.load_cert_chain(str(cert_path), str(key_path))
    client_ssl = ssl.create_default_context(cafile=str(cert_path))

    slow_got_request = threading.Event()
    stop_slow = threading.Event()

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(4)
    port: Final = server_sock.getsockname()[1]

    def _handle_conn(conn: socket.socket) -> None:
        tls_conn = server_ssl.wrap_socket(conn, server_side=True)
        try:
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = tls_conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
            if b"/slow" in buf:
                slow_got_request.set()
                stop_slow.wait(timeout=10.0)
            else:
                body = b'{"ok":true}'
                tls_conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode()
                    + b"Connection: close\r\n\r\n"
                    + body
                )
        finally:
            tls_conn.close()

    def _accept_loop() -> None:
        while not stop_slow.is_set():
            server_sock.settimeout(0.2)
            try:
                conn, _ = server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()

    accept_thread = threading.Thread(target=_accept_loop, daemon=True)
    accept_thread.start()

    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=client_ssl))
    transport = LiteLLMAiohttpTransport(client=session, ssl_verify=client_ssl, owns_session=False)
    try:
        slow_req = httpx.Request("POST", f"https://127.0.0.1:{port}/slow", json={"x": 1})
        fast_req = httpx.Request("POST", f"https://127.0.0.1:{port}/fast", json={"x": 2})

        slow_task = asyncio.create_task(transport.handle_async_request(slow_req))
        while not slow_got_request.is_set():
            await asyncio.sleep(0.01)

        slow_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await slow_task

        fast_resp = await transport.handle_async_request(fast_req)
        try:
            body = await fast_resp.aread()
            assert fast_resp.status_code == 200
            assert body == b'{"ok":true}'
        finally:
            await fast_resp.aclose()
    finally:
        stop_slow.set()
        server_sock.close()
        await session.close()
        accept_thread.join(timeout=2.0)
