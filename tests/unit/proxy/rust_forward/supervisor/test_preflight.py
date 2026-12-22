import sys
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.rust_forward.platform import Platform
from litellm.proxy.rust_forward.platform.posix import PosixPlatform
from litellm.proxy.rust_forward.platform.windows import WindowsPlatform
from litellm.proxy.rust_forward.server import Listener, PythonServer, Server
from litellm.proxy.rust_forward.supervisor import supervise
from litellm.proxy.rust_forward.supervisor.preflight import StartupError, gateway_binary, startup_check
from tests.unit.proxy.rust_forward.supervisor._support import python_server

POSIX: Final = PosixPlatform()
WINDOWS: Final = WindowsPlatform()
POSIX_ONLY: Final = pytest.mark.skipif(sys.platform == "win32", reason="runs a POSIX shebang gateway")


@pytest.mark.parametrize(
    ("platform", "server", "refusal"),
    [
        (POSIX, python_server(), None),
        (POSIX, python_server(Server.GUNICORN), None),
        (WINDOWS, python_server(), None),
        (WINDOWS, python_server(Server.GUNICORN), "does not support gunicorn on Windows"),
        (POSIX, python_server(Server.HYPERCORN), "does not support Hypercorn"),
        (POSIX, python_server(Server.GRANIAN), "does not support Granian"),
        (POSIX, python_server(listener=Listener.TLS), "does not support TLS on the public port"),
        (POSIX, python_server(listener=Listener.UNIX_SOCKET), "does not support a Unix socket on the public port"),
        (
            POSIX,
            python_server(Server.GUNICORN, Listener.INHERITED_FD),
            "does not support an inherited file descriptor on the public port",
        ),
    ],
)
def test_only_plain_tcp_on_a_supported_server_can_be_forwarded(
    platform: Platform, server: PythonServer, refusal: str | None
) -> None:
    expected: Final = "gateway" if refusal is None else StartupError(f"LITELLM_RUST_FIRST {refusal}")
    assert startup_check(platform, server, "gateway") == expected


@pytest.mark.parametrize(
    ("general_settings", "forwarded"),
    [
        ("disable_master_key: true\n  master_key: sk-old", False),
        ("disable_master_key: false\n  master_key: sk-old", True),
        ("master_key: sk-old", True),
    ],
    ids=["master-key-disabled", "master-key-on", "flag-unset"],
)
def test_a_config_that_disables_the_master_key_is_served_without_rust(
    general_settings: str, forwarded: bool, tmp_path: Path
) -> None:
    config: Final = tmp_path / "config.yaml"
    config.write_text(f"general_settings:\n  {general_settings}\n")
    refusal: Final = StartupError("LITELLM_RUST_FIRST does not support general_settings.disable_master_key")
    assert startup_check(POSIX, python_server(config_path=str(config)), "gateway") == (
        "gateway" if forwarded else refusal
    )


@pytest.mark.parametrize(
    ("root_settings", "included", "forwarded"),
    [
        ("master_key: sk-old", "general_settings:\n  disable_master_key: true\n", False),
        ("disable_master_key: true\n  master_key: sk-old", "", False),
        ("master_key: sk-old", "", True),
        ("master_key: sk-old", None, False),
    ],
    ids=["flag-only-in-the-include", "flag-beside-an-empty-include", "empty-include", "missing-include"],
)
def test_includes_are_merged_before_the_master_key_flag_is_read(
    root_settings: str, included: str | None, forwarded: bool, tmp_path: Path
) -> None:
    if included is not None:
        (tmp_path / "auth.yaml").write_text(included)
    config: Final = tmp_path / "config.yaml"
    config.write_text(f"include:\n  - auth.yaml\ngeneral_settings:\n  {root_settings}\n")
    refusal: Final = StartupError("LITELLM_RUST_FIRST does not support general_settings.disable_master_key")
    assert startup_check(POSIX, python_server(config_path=str(config)), "gateway") == (
        "gateway" if forwarded else refusal
    )


@pytest.mark.parametrize(
    ("server", "refusal"),
    [
        (python_server(Server.HYPERCORN), "does not support Hypercorn"),
        (python_server(), "requires the litellm-gateway binary from the litellm-proxy package"),
    ],
)
def test_a_refused_start_says_why_in_one_line_and_starts_nothing(
    server: PythonServer, refusal: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prepared: Final[list[bool]] = []
    refused: Final = supervise(
        server, ("python",), before_start=lambda: prepared.append(True), scripts_dir=str(tmp_path), platform=POSIX
    )
    assert (refused, prepared) == (StartupError(f"LITELLM_RUST_FIRST {refusal}"), [])
    assert (
        capsys.readouterr().err
        == f"LITELLM_RUST_FIRST {refusal}, so Python serves the public port without Rust forwarding\n"
    )


@POSIX_ONLY
def test_binary_is_found_only_in_the_environment_scripts_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts: Final = tmp_path / "scripts"
    elsewhere: Final = tmp_path / "elsewhere"
    scripts.mkdir()
    elsewhere.mkdir()
    binary: Final = elsewhere / "litellm-gateway"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(elsewhere))
    assert gateway_binary(POSIX, str(scripts)) is None
    assert gateway_binary(POSIX, str(elsewhere)) == str(binary)
