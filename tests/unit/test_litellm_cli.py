import datetime
import http.server
import json
import ssl
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
import truststore
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import NameOID

import litellm
from litellm.cli.main import cli

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_PYPROJECT: Final = Path(__file__).resolve().parents[2] / "pyproject.toml"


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
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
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

    assert "CERTIFICATE_VERIFY_FAILED" in output, output
    assert "LiteLLM Proxy Server Version" not in output, output


def test_lite_keeps_an_sdk_that_was_already_imported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setitem(sys.modules, "litellm", litellm)
    monkeypatch.setattr(litellm, "success_callback", ["kept"])
    monkeypatch.setattr(sys, "argv", ["lite", "--help"])

    with pytest.raises(SystemExit) as exited:
        cli()

    assert exited.value.code == 0
    assert "LiteLLM Proxy CLI - Manage your LiteLLM proxy server" in capsys.readouterr().out
    assert sys.modules["litellm"] is litellm
    assert litellm.success_callback == ["kept"]
