import datetime
import http.server
import json
import ssl
import sys
import threading
from collections.abc import Iterator
from ipaddress import IPv4Address
from pathlib import Path
from typing import Final

import httpx
import pytest
import truststore
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import NameOID

from litellm.cli.main import cli
from litellm.litellm_core_utils.cli_keyring import KeyringVault
from litellm.proxy.client.cli.commands.local_proxy import LocalProxyServer, _listener_tls


def _certificate(
    name: str, key: rsa.RSAPrivateKey, issuer: str, issuer_key: rsa.RSAPrivateKey, *, is_ca: bool
) -> x509.Certificate:
    return (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
        .not_valid_after(datetime.datetime(2120, 1, 1, tzinfo=datetime.timezone.utc))
        .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(IPv4Address("127.0.0.1"))]),
            critical=False,
        )
        .sign(issuer_key, hashes.SHA256())
    )


class _ReadinessHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body: Final = json.dumps({"status": "healthy", "litellm_version": "9.9.9-private-ca"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def private_ca_proxy(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    ca_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    server_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_file: Final = tmp_path / "ca.pem"
    chain_file: Final = tmp_path / "server.pem"
    ca_file.write_bytes(
        _certificate("private root", ca_key, "private root", ca_key, is_ca=True).public_bytes(Encoding.PEM)
    )
    chain_file.write_bytes(
        _certificate("localhost", server_key, "private root", ca_key, is_ca=False).public_bytes(Encoding.PEM)
        + server_key.private_bytes(Encoding.PEM, PrivateFormat.TraditionalOpenSSL, NoEncryption())
    )
    tls: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(chain_file)
    server: Final = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ReadinessHandler)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"https://localhost:{server.server_address[1]}", ca_file
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        truststore.extract_from_ssl()


def _lite_version_output(base_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    monkeypatch.setattr(sys, "argv", ["lite", "--base-url", base_url, "--version"])
    with pytest.raises(SystemExit):
        cli()
    return capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "linux", reason="SSL_CERT_FILE only stands in for the OS trust store on Linux")
def test_lite_reaches_a_proxy_signed_by_a_root_in_the_system_trust_store(
    private_ca_proxy: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    base_url, ca_file = private_ca_proxy
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))

    output: Final = _lite_version_output(base_url, monkeypatch, capsys)

    assert "LiteLLM Proxy Server Version: 9.9.9-private-ca" in output, output


def test_lite_rejects_a_proxy_signed_by_a_root_the_system_does_not_trust(
    private_ca_proxy: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    base_url, _ = private_ca_proxy
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    output: Final = _lite_version_output(base_url, monkeypatch, capsys)

    assert "Could not retrieve server version:" in output, output
    assert "LiteLLM Proxy Server Version" not in output, output


def test_https_local_proxy_requires_clients_to_trust_its_certificate(tmp_path: Path) -> None:
    relay_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    cert_file: Final = tmp_path / "relay.pem"
    key_file: Final = tmp_path / "relay-key.pem"
    cert_file.write_bytes(
        _certificate("local relay", relay_key, "local relay", relay_key, is_ca=False).public_bytes(Encoding.PEM)
    )
    key_file.write_bytes(relay_key.private_bytes(Encoding.PEM, PrivateFormat.TraditionalOpenSSL, NoEncryption()))
    listener_tls: Final = _listener_tls(cert_file, key_file)
    client_tls: Final = ssl.create_default_context(cafile=str(cert_file))

    with LocalProxyServer(
        0,
        "https://gateway.example",
        "test-local-key",
        "test-client",
        KeyringVault(),
        ssl.create_default_context(),
        listener_tls=listener_tls,
    ) as relay:
        url: Final = f"https://127.0.0.1:{relay.server_port}/v1/models"
        worker: Final = threading.Thread(target=relay.serve_forever, daemon=True)
        worker.start()
        try:
            with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
                httpx.get(url, trust_env=False, timeout=5)
            reply: Final = httpx.get(url, verify=client_tls, trust_env=False, timeout=5)
            assert (reply.status_code, reply.json()) == (
                401,
                {"error": {"message": "Use the local proxy key from lite local-proxy --show-key."}},
            )
        finally:
            relay.shutdown()
            worker.join()
