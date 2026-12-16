import datetime
import http.server
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from ipaddress import IPv4Address
from pathlib import Path
from typing import Final

import certifi
import httpx
import pytest
import truststore
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from litellm.cli.main import cli
from litellm.litellm_core_utils.cli_keyring import KeyringVault
from litellm.proxy.client.cli.commands.local_proxy import LocalProxyServer, _listener_tls


def _certificate(
    name: str, key: rsa.RSAPrivateKey, issuer: str, issuer_key: rsa.RSAPrivateKey, *, is_ca: bool
) -> x509.Certificate:
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    return (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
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


def _requests_install(version: str, tmp_path: Path) -> Path:
    prepared_root: Final = os.environ.get("LITE_TLS_REQUESTS_ROOT")
    if prepared_root:
        return Path(prepared_root) / f"requests-{version}"
    uv: Final = shutil.which("uv")
    assert uv is not None, "uv installs the requests version under test"
    target: Final = tmp_path / f"requests-{version}"
    subprocess.run(
        [uv, "pip", "install", "--quiet", "--no-deps", "--target", str(target), f"requests=={version}"],
        check=True,
        timeout=300,
    )
    return target


def _where_returning(bundle: Path) -> str:
    return f"def where() -> str:\n    return {str(bundle)!r}\n"


def _bundled_through_certifi(bundle: Path, requests_dir: Path, tmp_path: Path) -> tuple[str, ...]:
    certifi_package: Final = tmp_path / "certifi-with-private-root" / "certifi"
    certifi_package.mkdir(parents=True)
    (certifi_package / "__init__.py").write_text(_where_returning(bundle))
    return str(requests_dir), str(certifi_package.parent)


def _bundled_through_a_distro_patched_requests(bundle: Path, requests_dir: Path, tmp_path: Path) -> tuple[str, ...]:
    patched: Final = tmp_path / "requests-with-distro-certs"
    shutil.copytree(requests_dir / "requests", patched / "requests")
    (patched / "requests" / "certs.py").write_text(_where_returning(bundle))
    return (str(patched),)


@pytest.mark.parametrize(
    "requests_version",
    [
        pytest.param("2.32.4", id="last-requests-with-a-preloaded-ssl-context"),
        pytest.param("2.32.5", id="first-requests-without-a-preloaded-ssl-context"),
    ],
)
@pytest.mark.parametrize(
    "bundled_through",
    [
        pytest.param(_bundled_through_certifi, id="certifi-bundle"),
        pytest.param(_bundled_through_a_distro_patched_requests, id="distro-patched-requests-bundle"),
    ],
)
def test_lite_reaches_a_proxy_signed_by_a_root_only_the_requests_ca_bundle_trusts(
    requests_version: str,
    bundled_through: Callable[[Path, Path, Path], tuple[str, ...]],
    private_ca_proxy: tuple[str, Path],
    tmp_path: Path,
):
    base_url, ca_file = private_ca_proxy
    bundle: Final = tmp_path / "bundle-with-private-root.pem"
    bundle.write_bytes(Path(certifi.where()).read_bytes() + ca_file.read_bytes())
    no_system_roots: Final = tmp_path / "no-system-roots.pem"
    no_system_roots.write_text("")
    inherited: Final = {
        key: value
        for key, value in os.environ.items()
        if key not in {"REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_DIR"}
    }
    import_paths: Final = (
        *bundled_through(bundle, _requests_install(requests_version, tmp_path), tmp_path),
        *filter(None, inherited.get("PYTHONPATH", "").split(os.pathsep)),
    )
    run_lite: Final = (
        f"import sys; sys.path[:0] = {import_paths!r}; import requests; "
        f"assert requests.__version__ == {requests_version!r}, requests.__version__; "
        "from litellm.cli.main import cli; cli()"
    )

    lite: Final = subprocess.run(
        [sys.executable, "-I", "-c", run_lite, "--base-url", base_url, "--version"],
        env={**inherited, "SSL_CERT_FILE": str(no_system_roots)},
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
