import datetime
import http.server
import importlib.metadata
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import certifi
import pytest
import truststore
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import NameOID
from packaging.requirements import Requirement

from litellm.cli.main import cli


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


def _certifi_bundle_with(ca_file: Path, tmp_path: Path) -> Path:
    bundle: Final = tmp_path / "certifi-bundle.pem"
    bundle.write_bytes(Path(certifi.where()).read_bytes() + ca_file.read_bytes())
    package: Final = tmp_path / "certifi-with-private-root" / "certifi"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f"def where() -> str:\n    return {str(bundle)!r}\n")
    return package.parent


def _lowest_requests_allowed_by(extra: str) -> str:
    declared: Final = tuple(Requirement(spec) for spec in importlib.metadata.requires("litellm") or ())
    floored: Final = next(
        (
            requirement
            for requirement in declared
            if requirement.name == "requests"
            and requirement.marker is not None
            and requirement.marker.evaluate({"extra": extra})
        ),
        None,
    )
    assert floored is not None, f"litellm[{extra}] runs lite with truststore, so it must set a floor on requests"
    return next(spec.version for spec in floored.specifier if spec.operator == ">=")


def _requests_install(version: str, tmp_path: Path) -> Path:
    uv: Final = shutil.which("uv")
    assert uv is not None, "uv installs the requests version under test"
    target: Final = tmp_path / f"requests-{version}"
    subprocess.run(
        [uv, "pip", "install", "--quiet", "--no-deps", "--target", str(target), f"requests=={version}"],
        check=True,
        timeout=300,
    )
    return target


@pytest.mark.parametrize("extra", ["cli", "proxy"])
def test_lite_reaches_a_proxy_signed_by_a_root_only_certifi_trusts_on_the_lowest_requests_allowed(
    extra: str, private_ca_proxy: tuple[str, Path], tmp_path: Path
):
    base_url, ca_file = private_ca_proxy
    requests_dir: Final = _requests_install(_lowest_requests_allowed_by(extra), tmp_path)
    certifi_dir: Final = _certifi_bundle_with(ca_file, tmp_path)
    no_system_roots: Final = tmp_path / "no-system-roots.pem"
    no_system_roots.write_text("")
    inherited: Final = {
        key: value
        for key, value in os.environ.items()
        if key not in {"REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_DIR"}
    }
    python_path: Final = os.pathsep.join(
        filter(None, (str(requests_dir), str(certifi_dir), inherited.get("PYTHONPATH")))
    )

    lite: Final = subprocess.run(
        [sys.executable, "-P", "-c", "from litellm.cli.main import cli; cli()", "--base-url", base_url, "--version"],
        env={**inherited, "PYTHONPATH": python_path, "SSL_CERT_FILE": str(no_system_roots)},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert "LiteLLM Proxy Server Version: 9.9.9-private-ca" in lite.stdout, lite.stdout + lite.stderr


def test_lite_rejects_a_proxy_signed_by_a_root_the_system_does_not_trust(
    private_ca_proxy: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    base_url, _ = private_ca_proxy
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    output: Final = _lite_version_output(base_url, monkeypatch, capsys)

    assert "Could not retrieve server version:" in output, output
    assert "LiteLLM Proxy Server Version" not in output, output
