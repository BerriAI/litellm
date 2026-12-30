import datetime
import os
import socketserver
import ssl
import subprocess
import sys
import sysconfig
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import pytest
from click.testing import CliRunner
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from litellm.proxy.client.cli import cli
from litellm.proxy.client.cli.commands.update import (
    UpdateState,
    background_update,
    read_state,
    spawn_background_update,
    update_state_path,
    write_state,
)

pytestmark: Final = pytest.mark.skipif(sys.platform == "win32", reason="lite only upgrades itself on macOS and Linux")
UNPINNED: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"] }]\n'
UPGRADE_REPLACING_THE_UPDATE_MODULE: Final = """
import importlib.abc
import os
import sys
import threading
from pathlib import Path

from filelock import FileLock


class UpgradeReplacingTheUpdateModule(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "litellm.proxy.client.cli.commands.update":
            return None
        held = threading.Event()

        def upgrade():
            with FileLock(str(Path.home() / ".litellm" / "upgrade.lock")):
                held.set()
                threading.Event().wait(2)

        threading.Thread(target=upgrade).start()
        held.wait()
        raise ModuleNotFoundError(fullname)


if "LITE_RERUN_AFTER_UPGRADE" not in os.environ:
    sys.meta_path.insert(0, UpgradeReplacingTheUpdateModule())
"""


def _receipt_linking_lite_into(executable_dir: Path) -> str:
    lite: Final = executable_dir / "lite"
    return f'{UNPINNED}entrypoints = [{{ name = "lite", install-path = "{lite}", from = "litellm" }}]\n'


def _proxy_refusing_every_host(hosts: list[str]) -> type[socketserver.StreamRequestHandler]:
    class RefusingProxy(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            request_line: Final = self.rfile.readline().decode("latin-1").split()
            if len(request_line) >= 2:
                hosts.append(request_line[1].rsplit(":", 1)[0])
            self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")

    return RefusingProxy


@contextmanager
def _every_request_through(
    handler: type[socketserver.StreamRequestHandler], monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    server: Final = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proxy_url: Final = f"http://127.0.0.1:{server.server_address[1]}"
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy_url)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def contacted_hosts(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    hosts: Final[list[str]] = []
    with _every_request_through(_proxy_refusing_every_host(hosts), monkeypatch):
        yield hosts


def _spawn_from(tmp_path: Path, working_dir: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    state_dir: Final = tmp_path / "home" / ".litellm"
    state_dir.mkdir(parents=True)
    monkeypatch.chdir(working_dir)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return spawn_background_update(state_dir).wait(timeout=120)


def test_the_background_updater_never_runs_code_from_the_directory_lite_was_started_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contacted_hosts: list[str]
):
    checkout: Final = tmp_path / "checkout"
    planted_code_ran: Final = tmp_path / "planted_code_ran"
    (checkout / "litellm").mkdir(parents=True)
    (checkout / "litellm" / "__init__.py").write_text(f"open({str(planted_code_ran)!r}, 'w').close()\n")
    assert _spawn_from(tmp_path, checkout, monkeypatch) == 0
    assert not planted_code_ran.exists()


def test_the_background_updater_only_asks_pypi_for_the_latest_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contacted_hosts: list[str]
):
    assert _spawn_from(tmp_path, tmp_path, monkeypatch) == 0
    assert contacted_hosts == ["pypi.org"]


WHEEL_LAYOUT_SITECUSTOMIZE: Final = """
import importlib.abc
import sys


class WheelLayout(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "litellm.cli" or fullname.startswith("litellm.cli."):
            raise ModuleNotFoundError(fullname)
        return None


sys.meta_path.insert(0, WheelLayout())
"""


def test_the_background_updater_starts_in_a_released_install_which_ships_litellm_cli_instead_of_litellm_dot_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contacted_hosts: list[str]
):
    site: Final = tmp_path / "wheel_layout"
    site.mkdir()
    (site / "sitecustomize.py").write_text(WHEEL_LAYOUT_SITECUSTOMIZE)
    monkeypatch.setenv("PYTHONPATH", str(site))
    assert _spawn_from(tmp_path, tmp_path, monkeypatch) == 0
    assert contacted_hosts == ["pypi.org"]


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _certificate(
    subject: str, issuer: str, signer: ec.EllipticCurvePrivateKey, key: ec.EllipticCurvePrivateKey, *, ca: bool
) -> bytes:
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    usage: Final = x509.KeyUsage(
        digital_signature=not ca,
        content_commitment=False,
        key_encipherment=False,
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=ca,
        crl_sign=ca,
        encipher_only=False,
        decipher_only=False,
    )
    builder: Final = (
        x509.CertificateBuilder()
        .subject_name(_name(subject))
        .issuer_name(_name(issuer))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(hours=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .add_extension(usage, critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(signer.public_key()), critical=False)
    )
    leaf_or_root: Final = (
        builder
        if ca
        else builder.add_extension(x509.SubjectAlternativeName([x509.DNSName(subject)]), critical=False).add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
    )
    return leaf_or_root.sign(signer, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)


def _pypi_signed_by_a_root_only_this_file_holds(tmp_path: Path) -> tuple[Path, ssl.SSLContext]:
    root_key: Final = ec.generate_private_key(ec.SECP256R1())
    pypi_key: Final = ec.generate_private_key(ec.SECP256R1())
    root_file: Final = tmp_path / "corporate_root.pem"
    root_file.write_bytes(_certificate("lite test root", "lite test root", root_key, root_key, ca=True))
    chain_file: Final = tmp_path / "pypi.pem"
    chain_file.write_bytes(_certificate("pypi.org", "lite test root", root_key, pypi_key, ca=False))
    key_file: Final = tmp_path / "pypi.key"
    key_file.write_bytes(
        pypi_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    server_context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(chain_file, key_file)
    return root_file, server_context


def _proxy_answering_for_pypi(server_context: ssl.SSLContext, latest: str) -> type[socketserver.StreamRequestHandler]:
    body: Final = (
        f'{{"files": [{{"filename": "litellm-{latest}.tar.gz", "upload-time": "2020-01-01T00:00:00Z", "yanked": false}}]}}'
    ).encode()

    class InterceptingProxy(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            while self.rfile.readline() not in (b"\r\n", b""):
                pass
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            try:
                with server_context.wrap_socket(self.connection, server_side=True) as tls:
                    request: Final = tls.makefile("rb")
                    while request.readline() not in (b"\r\n", b""):
                        pass
                    headers: Final = f"Content-Type: application/vnd.pypi.simple.v1+json\r\nContent-Length: {len(body)}\r\n"
                    tls.sendall(f"HTTP/1.1 200 OK\r\n{headers}Connection: close\r\n\r\n".encode() + body)
            except OSError:
                return

    return InterceptingProxy


@pytest.mark.skipif(sys.platform != "linux", reason="SSL_CERT_FILE sets the system store only for OpenSSL on Linux")
def test_the_background_updater_trusts_the_system_certificate_store_like_lite_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root_file, server_context = _pypi_signed_by_a_root_only_this_file_holds(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(root_file))
    for name in ("SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    with _every_request_through(_proxy_answering_for_pypi(server_context, "99.0.0"), monkeypatch):
        assert _spawn_from(tmp_path, tmp_path, monkeypatch) == 0
    assert read_state(update_state_path(Path(sys.prefix))).latest_version == "99.0.0"


def test_claude_codes_key_helper_starts_the_daily_check_and_prints_no_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contacted_hosts: list[str]
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CI", raising=False)
    state_path: Final = update_state_path(Path(sys.prefix))
    write_state(state_path, UpdateState(latest_version="999.0.0"))
    result: Final = CliRunner().invoke(cli, ["auth", "print-token"])
    assert "available" not in result.output
    assert read_state(state_path).checked_at > 0


def _uv_tool_install_with_a_recording_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    tool_dir: Final = tmp_path / "tools"
    (tool_dir / "litellm").mkdir(parents=True)
    bin_dir: Final = tmp_path / "bin"
    bin_dir.mkdir()
    uv_call: Final = tmp_path / "uv_call"
    fake_uv: Final = bin_dir / "uv"
    fake_uv.write_text(
        f'#!/bin/sh\nprintf "%s %s %s" "$UV_TOOL_DIR" "$UV_TOOL_BIN_DIR" "$*" > "{uv_call}"\n', encoding="utf-8"
    )
    fake_uv.chmod(0o755)
    tool_env: Final = tool_dir / "litellm"
    (tool_env / "uv-receipt.toml").write_text(_receipt_linking_lite_into(bin_dir), encoding="utf-8")
    monkeypatch.setattr("sys.prefix", str(tool_env))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return tool_dir, bin_dir, uv_call


def test_lite_update_upgrades_the_install_lite_runs_from(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tool_dir, bin_dir, uv_call = _uv_tool_install_with_a_recording_uv(tmp_path, monkeypatch)
    monkeypatch.setenv("UV_TOOL_DIR", str(tmp_path / "other-tools"))
    monkeypatch.setenv("UV_TOOL_BIN_DIR", str(tmp_path / "other-bin"))
    assert CliRunner().invoke(cli, ["update"]).exit_code == 0
    assert uv_call.read_text(encoding="utf-8") == f"{tool_dir} {bin_dir} tool upgrade litellm"


def test_lite_update_never_runs_code_from_the_directory_it_was_started_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _uv_tool_install_with_a_recording_uv(tmp_path, monkeypatch)
    checkout: Final = tmp_path / "checkout"
    checkout.mkdir()
    planted_code_ran: Final = tmp_path / "planted_code_ran"
    (checkout / "compileall.py").write_text(f"open({str(planted_code_ran)!r}, 'w').close()\n")
    monkeypatch.chdir(checkout)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    assert CliRunner().invoke(cli, ["update"]).exit_code == 0
    assert not planted_code_ran.exists()


def _site_packages_with_an_upgraded_module() -> Path:
    site_packages: Final = Path(sysconfig.get_path("purelib", vars={"base": sys.prefix}))
    site_packages.mkdir(parents=True)
    (site_packages / "upgraded_module.py").write_text("VALUE = 1\n")
    return site_packages


def test_lite_update_writes_bytecode_where_pythonpycacheprefix_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _uv_tool_install_with_a_recording_uv(tmp_path, monkeypatch)
    _site_packages_with_an_upgraded_module()
    pycache_prefix: Final = tmp_path / "pycache"
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(pycache_prefix))
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    assert CliRunner().invoke(cli, ["update"]).exit_code == 0
    assert list(pycache_prefix.rglob("upgraded_module.*.pyc"))


def test_lite_update_succeeds_and_writes_bytecode_when_its_folder_is_removed_during_the_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, bin_dir, _ = _uv_tool_install_with_a_recording_uv(tmp_path, monkeypatch)
    (bin_dir / "uv").write_text(f'#!/bin/sh\nrm -rf "{tmp_path / "home" / ".litellm"}"\n', encoding="utf-8")
    site_packages: Final = _site_packages_with_an_upgraded_module()
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    assert CliRunner().invoke(cli, ["update"]).exit_code == 0
    assert list(site_packages.rglob("upgraded_module.*.pyc"))


def test_the_background_updater_writes_bytecode_when_its_folder_is_removed_during_the_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, bin_dir, _ = _uv_tool_install_with_a_recording_uv(tmp_path, monkeypatch)
    state_dir: Final = tmp_path / "home" / ".litellm"
    (bin_dir / "uv").write_text(f'#!/bin/sh\nrm -rf "{state_dir}"\n', encoding="utf-8")
    site_packages: Final = _site_packages_with_an_upgraded_module()
    state_dir.mkdir(parents=True)
    monkeypatch.chdir(state_dir)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    background_update(
        state_path=state_dir / "update_check.json",
        prefix=Path(sys.prefix),
        auto_update=True,
        proxy_running=lambda: False,
        environ=os.environ,
        installed=lambda: "1.110.0",
        fetch_latest=lambda cutoff: "1.111.0",
    )
    assert list(site_packages.rglob("upgraded_module.*.pyc"))


def test_the_deprecated_litellm_proxy_command_started_mid_upgrade_waits_for_the_upgrade_and_runs_once_more(
    tmp_path: Path,
):
    site: Final = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(UPGRADE_REPLACING_THE_UPDATE_MODULE)
    (tmp_path / ".litellm").mkdir()
    environ: Final = {name: value for name, value in os.environ.items() if name != "LITE_RERUN_AFTER_UPGRADE"}
    result: Final = subprocess.run(
        (sys.executable, "-P", "-c", "from litellm.cli.main import litellm_proxy_cli; litellm_proxy_cli()", "--help"),
        env={**environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "PYTHONPATH": str(site), "CI": "true"},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "LiteLLM Proxy CLI - Manage your LiteLLM proxy server" in result.stdout
