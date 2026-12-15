import datetime
import os
import socketserver
import ssl
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from typing import Final

import pytest
from click.testing import CliRunner
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from filelock import FileLock, Timeout

from litellm.cli.main import UPGRADE_LOCK
from litellm.proxy.client.cli import cli
from litellm.proxy.client.cli.commands.update import (
    CHECK_INTERVAL_SECONDS,
    MANUAL_UPGRADE_HINT,
    UpdateState,
    background_update,
    latest_stable_version,
    notify_and_schedule_update,
    read_state,
    schedule_update_check,
    spawn_background_update,
    update_state_path,
    upgrade_command,
    write_state,
)

pytestmark: Final = pytest.mark.skipif(sys.platform == "win32", reason="lite only upgrades itself on macOS and Linux")
NOW: Final = 1_800_000_000.0
UNPINNED: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"] }]\n'
PINNED: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"], specifier = "==1.110.0" }]\n'
GIT: Final = '[tool]\nrequirements = [{ name = "litellm", git = "https://github.com/BerriAI/litellm.git?rev=main" }]\n'
EDITABLE: Final = '[tool]\nrequirements = [{ name = "litellm", editable = "/src/litellm" }]\n'
PROXY: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["proxy"] }]\n'
UV: Final = "/opt/uv/bin/uv"
UPGRADE: Final = (UV, "tool", "upgrade", "litellm")
LITE: Final = "from litellm.cli.main import cli; cli()"


def _receipt_linking_lite_into(executable_dir: Path) -> str:
    lite: Final = executable_dir / "lite"
    return f'{UNPINNED}entrypoints = [{{ name = "lite", install-path = "{lite}", from = "litellm" }}]\n'


def _which_uv(name: str) -> str | None:
    return UV if name == "uv" else None


def _tool_env(tmp_path: Path, receipt: str | None) -> Path:
    if receipt is not None:
        (tmp_path / "uv-receipt.toml").write_text(receipt, encoding="utf-8")
    return tmp_path


def _launch(
    state_path: Path,
    *,
    subcommand: str | None = "claude",
    interactive: bool = True,
    ci: bool = False,
    receipt: str | None = UNPINNED,
):
    spawned: Final[list[bool]] = []
    notices: Final[list[str]] = []
    notify_and_schedule_update(
        subcommand,
        interactive=interactive,
        environ={"CI": "true"} if ci else {},
        now=NOW,
        state_path=state_path,
        prefix=_tool_env(state_path.parent, receipt),
        installed="1.110.0",
        which=_which_uv,
        spawn=lambda working_dir: spawned.append(True),
        notify=notices.append,
    )
    return len(spawned), notices


def _background(tmp_path: Path, *, receipt: str | None = UNPINNED, latest: str | None = "1.111.0", auto_update=True):
    ran: Final[list[tuple[str, ...]]] = []
    state_path: Final = tmp_path / "state" / "update_check.json"
    background_update(
        state_path=state_path,
        prefix=_tool_env(tmp_path, receipt),
        auto_update=auto_update,
        installed="1.110.0",
        fetch_latest=lambda: latest,
        run=lambda command, env: ran.append(command),
        which=_which_uv,
    )
    return ran, read_state(state_path)


@pytest.mark.parametrize(
    "receipt",
    [
        None,
        "not = [toml",
        PINNED,
        GIT,
        EDITABLE,
        '[tool]\nrequirements = [{ name = "ruff" }]\n',
        '[tool]\nrequirements = [{ name = "litellm", extras = ["proxy"] }]\n',
        '[tool]\nrequirements = [{ name = "litellm", extras = ["cli", "proxy"] }]\n',
        '[tool]\nrequirements = [{ name = "litellm" }]\n',
    ],
)
def test_an_install_that_is_not_an_unpinned_uv_tool_is_never_upgraded(tmp_path: Path, receipt: str | None):
    assert upgrade_command(_tool_env(tmp_path, receipt), _which_uv) is None
    assert _background(tmp_path, receipt=receipt)[0] == []


def test_an_unpinned_uv_tool_without_uv_on_the_machine_is_not_upgraded(tmp_path: Path):
    assert upgrade_command(_tool_env(tmp_path, UNPINNED), lambda name: None) is None


@pytest.mark.parametrize(("platform", "expected"), [("linux", UPGRADE), ("darwin", UPGRADE), ("win32", None)])
def test_lite_never_upgrades_itself_on_windows(tmp_path: Path, platform: str, expected: tuple[str, ...] | None):
    assert upgrade_command(_tool_env(tmp_path, UNPINNED), _which_uv, platform=platform) == expected


def test_background_update_upgrades_an_unpinned_uv_tool_to_a_newer_release(tmp_path: Path):
    ran, state = _background(tmp_path)
    assert ran == [UPGRADE]
    assert state.latest_version == "1.111.0"


@pytest.mark.parametrize("latest", ["1.110.0", "1.109.5", "not-a-version"])
def test_background_update_leaves_the_install_alone_without_a_newer_release(tmp_path: Path, latest: str):
    assert _background(tmp_path, latest=latest)[0] == []


def test_background_update_lets_uv_decide_when_pypi_cannot_be_reached(tmp_path: Path):
    ran, state = _background(tmp_path, latest=None)
    assert ran == [UPGRADE]
    assert state.latest_version is None


def test_lite_waits_on_the_lock_the_background_upgrade_holds_while_uv_runs(tmp_path: Path):
    home_lock: Final = tmp_path / UPGRADE_LOCK
    held_while_running: Final[list[bool]] = []

    def run(command: tuple[str, ...], env: Mapping[str, str]) -> None:
        try:
            with FileLock(str(home_lock), timeout=0):
                held_while_running.append(False)
        except Timeout:
            held_while_running.append(True)

    background_update(
        state_path=tmp_path / ".litellm" / "update_check.json",
        prefix=_tool_env(tmp_path, UNPINNED),
        auto_update=True,
        installed="1.110.0",
        fetch_latest=lambda: "1.111.0",
        run=run,
        which=_which_uv,
    )
    assert held_while_running == [True]
    with FileLock(str(home_lock), timeout=0):
        pass


def test_auto_update_turned_off_still_records_the_latest_release_but_does_not_upgrade(tmp_path: Path):
    ran, state = _background(tmp_path, auto_update=False)
    assert ran == []
    assert state.latest_version == "1.111.0"


def test_first_interactive_launch_starts_one_check_and_the_next_waits_a_day(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    assert _launch(state_path) == (1, [])
    assert _launch(state_path) == (0, [])
    write_state(state_path, UpdateState(checked_at=NOW - CHECK_INTERVAL_SECONDS))
    assert _launch(state_path) == (1, [])


def test_each_install_in_one_home_folder_starts_its_own_daily_check(tmp_path: Path):
    pip_venv: Final = tmp_path / "venv"
    install_script_tool: Final = tmp_path / "tools" / "litellm"
    install_script_tool.mkdir(parents=True)
    _tool_env(install_script_tool, UNPINNED)
    spawned: Final[list[Path]] = []

    def launch(prefix: Path) -> int:
        before: Final = len(spawned)
        notify_and_schedule_update(
            "claude",
            interactive=True,
            environ={},
            now=NOW,
            state_path=update_state_path(prefix),
            prefix=prefix,
            installed="1.110.0",
            which=_which_uv,
            spawn=spawned.append,
            notify=lambda message: None,
        )
        return len(spawned) - before

    assert launch(pip_venv) == 1
    assert launch(install_script_tool) == 1
    assert launch(install_script_tool) == 0


def test_launches_at_the_same_moment_start_only_one_check(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    launches: Final = 8
    every_launch_read_the_stale_state: Final = Barrier(launches)
    spawned: Final[list[Path]] = []

    def launch(_: int) -> None:
        notify_and_schedule_update(
            "claude",
            interactive=True,
            environ={},
            now=NOW,
            state_path=state_path,
            prefix=tmp_path,
            installed="1.110.0",
            spawn=spawned.append,
            notify=lambda message: every_launch_read_the_stale_state.wait(timeout=30),
        )

    with ThreadPoolExecutor(launches) as pool:
        tuple(pool.map(launch, range(launches)))
    assert len(spawned) == 1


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
    body: Final = f'{{"info": {{"version": "{latest}", "yanked": false}}}}'.encode()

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
                    headers: Final = f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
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


def test_a_known_newer_release_is_announced_on_every_interactive_launch(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(checked_at=NOW, latest_version="1.111.0"))
    spawned, notices = _launch(state_path)
    assert spawned == 0
    assert notices == ["lite 1.111.0 is available (you have 1.110.0). Run `lite update` to upgrade."]


def test_an_install_lite_update_cannot_upgrade_is_told_how_to_upgrade_instead(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(checked_at=NOW, latest_version="1.111.0"))
    notices: Final = _launch(state_path, receipt=None)[1]
    assert notices == [f"lite 1.111.0 is available (you have 1.110.0). {MANUAL_UPGRADE_HINT}."]
    assert "lite update" not in notices[0]


def test_a_uv_tool_with_other_extras_is_told_to_upgrade_with_uv_and_never_to_reinstall_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(checked_at=NOW, latest_version="1.111.0"))
    notices: Final = _launch(state_path, receipt=PROXY)[1]
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    refusal: Final = CliRunner().invoke(cli, ["update"])
    assert len(notices) == 1
    assert refusal.exit_code == 1
    assert "`uv tool upgrade litellm`" in notices[0]
    assert "`uv tool upgrade litellm`" in refusal.output
    assert "'litellm[cli]'" not in notices[0] + refusal.output
    assert "install-cli.sh" not in refusal.output


def test_offline_mode_gets_no_notice_and_no_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")
    assert _launch(state_path) == (0, [])
    assert read_state(state_path).checked_at == 0


@pytest.mark.parametrize(
    "quiet",
    [
        {"interactive": False},
        {"ci": True},
        {"subcommand": "update"},
        {"receipt": PINNED},
        {"receipt": GIT},
        {"receipt": EDITABLE},
        {"receipt": '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"], specifier = ">=1.100" }]\n'},
    ],
)
def test_scripts_ci_lite_update_itself_and_installs_pinned_by_their_user_get_no_notice_and_no_check(
    tmp_path: Path, quiet: dict[str, bool | str]
):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    assert _launch(state_path, **quiet) == (0, [])
    assert read_state(state_path).checked_at == 0


@pytest.mark.parametrize(
    ("environ", "receipt", "expected"), [({}, UNPINNED, 1), ({"CI": "1"}, UNPINNED, 0), ({}, PINNED, 0)]
)
def test_a_launch_no_one_watches_starts_the_daily_check_unless_ci_or_pinned(
    tmp_path: Path, environ: dict[str, str], receipt: str, expected: int
):
    state_path: Final = tmp_path / "update_check.json"
    spawned: Final[list[Path]] = []
    for _ in range(2):
        schedule_update_check(
            environ=environ,
            now=NOW,
            state_path=state_path,
            prefix=_tool_env(tmp_path, receipt),
            spawn=spawned.append,
        )
    assert len(spawned) == expected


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


@pytest.mark.parametrize("closed_stream", ["0<&-", "2>&-"])
def test_lite_runs_when_started_with_its_stdin_or_stderr_closed(closed_stream: str):
    terminal_parent, terminal = os.openpty()
    try:
        result: Final = subprocess.run(
            ("/bin/sh", "-c", f'exec "$0" -P -c "$1" config get {closed_stream}', sys.executable, LITE),
            stdin=terminal,
            stdout=subprocess.PIPE,
            check=False,
            timeout=120,
        )
    finally:
        os.close(terminal)
        os.close(terminal_parent)
    assert result.returncode == 0
    assert result.stdout == b"(no config set)\n"


@pytest.mark.parametrize(
    ("project", "expected"),
    [
        ({"info": {"version": "1.111.1", "yanked": False}}, "1.111.1"),
        ({"info": {"version": "1.111.1", "yanked": True}}, None),
        ({"message": "Not Found"}, None),
    ],
)
def test_latest_stable_version_skips_yanked_and_malformed_projects(project: dict[str, object], expected: str | None):
    assert latest_stable_version(project) == expected


def test_lite_update_refuses_to_touch_an_install_it_does_not_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    result: Final = CliRunner().invoke(cli, ["update"])
    assert result.exit_code == 1
    assert "pip install --upgrade 'litellm[cli]'" in result.output


def test_auto_update_config_defaults_on_and_can_be_turned_off():
    from litellm.proxy.client.cli.commands.config import auto_update_enabled

    assert auto_update_enabled() is True
    assert CliRunner().invoke(cli, ["config", "set", "auto_update", "off"]).exit_code == 0
    assert auto_update_enabled() is False


def test_background_update_upgrades_the_install_lite_runs_from_without_the_proxy_credentials(tmp_path: Path):
    tool_dir: Final = tmp_path / "tools"
    (tool_dir / "litellm").mkdir(parents=True)
    envs: Final[list[Mapping[str, str]]] = []
    background_update(
        state_path=tmp_path / "state" / "update_check.json",
        prefix=_tool_env(tool_dir / "litellm", _receipt_linking_lite_into(tmp_path / "bin")),
        auto_update=True,
        environ={
            "PATH": "/usr/bin",
            "UV_TOOL_DIR": str(tmp_path / "other-tools"),
            "UV_TOOL_BIN_DIR": str(tmp_path / "other-bin"),
            "LITELLM_PROXY_API_KEY": "key",
        },
        installed="1.110.0",
        fetch_latest=lambda: "1.111.0",
        run=lambda command, env: envs.append(env),
        which=_which_uv,
    )
    assert envs == [{"PATH": "/usr/bin", "UV_TOOL_DIR": str(tool_dir), "UV_TOOL_BIN_DIR": str(tmp_path / "bin")}]


def test_lite_update_upgrades_the_install_lite_runs_from(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    monkeypatch.setattr("sys.prefix", str(_tool_env(tool_dir / "litellm", _receipt_linking_lite_into(bin_dir))))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("UV_TOOL_DIR", str(tmp_path / "other-tools"))
    monkeypatch.setenv("UV_TOOL_BIN_DIR", str(tmp_path / "other-bin"))
    assert CliRunner().invoke(cli, ["update"]).exit_code == 0
    assert uv_call.read_text(encoding="utf-8") == f"{tool_dir} {bin_dir} tool upgrade litellm"
