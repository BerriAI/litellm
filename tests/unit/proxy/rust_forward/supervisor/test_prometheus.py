import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.rust_forward import supervisor
from litellm.proxy.rust_forward.mode import prepared_prometheus_multiproc_dir, rust_forward_mode
from litellm.proxy.rust_forward.platform import Platform, PlatformListener
from litellm.proxy.rust_forward.platform.posix import PosixPlatform
from litellm.proxy.rust_forward.server import PythonServer
from litellm.proxy.rust_forward.supervisor.children import python_spec, rust_spec
from litellm.proxy.rust_forward.supervisor.prometheus import shared_multiproc_dir, supervised_multiproc_dir
from litellm.proxy.server_listener import InheritedFd
from tests.unit.proxy.rust_forward.supervisor._support import python_server

POSIX: Final = PosixPlatform()
POSIX_ONLY: Final = pytest.mark.skipif(sys.platform == "win32", reason="runs a POSIX shebang gateway")
PROMETHEUS_CONFIG: Final = "litellm_settings:\n  callbacks: [prometheus]\n"


@pytest.fixture
def unset_multiproc_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)


def _config(tmp_path: Path, text: str) -> str:
    path: Final = tmp_path / "config.yaml"
    path.write_text(text)
    return str(path)


def _stale_samples(directory: Path) -> Path:
    directory.mkdir(exist_ok=True)
    stale: Final = directory / "counter_123.db"
    stale.write_bytes(b"samples of an exited process")
    return stale


@pytest.mark.usefixtures("unset_multiproc_dir")
def test_a_config_naming_prometheus_gets_the_operators_dir_created_and_wiped(tmp_path: Path) -> None:
    configured: Final = tmp_path / "multiproc"
    stale: Final = _stale_samples(configured)
    environ: Final = {"prometheus_multiproc_dir": str(configured)}
    assert shared_multiproc_dir(_config(tmp_path, PROMETHEUS_CONFIG), environ) == str(configured)
    assert environ["PROMETHEUS_MULTIPROC_DIR"] == str(configured)
    assert not stale.exists()


@pytest.mark.usefixtures("unset_multiproc_dir")
def test_each_supervisor_without_an_operator_dir_gets_its_own_new_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    config: Final = _config(tmp_path, "litellm_settings:\n  callbacks: prometheus\n")
    first: Final[dict[str, str]] = {}
    second: Final[dict[str, str]] = {}
    first_dir: Final = shared_multiproc_dir(config, first)
    running: Final = _stale_samples(Path(first_dir or ""))
    second_dir: Final = shared_multiproc_dir(config, second)
    assert first == {"PROMETHEUS_MULTIPROC_DIR": first_dir}
    assert second == {"PROMETHEUS_MULTIPROC_DIR": second_dir}
    assert first_dir != second_dir
    assert Path(first_dir or "").parent == tmp_path
    assert os.path.isdir(second_dir or "")
    assert running.exists()


@pytest.mark.usefixtures("unset_multiproc_dir")
def test_a_dir_the_supervisor_created_is_removed_when_it_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    environ: Final[dict[str, str]] = {}
    with supervised_multiproc_dir(_config(tmp_path, PROMETHEUS_CONFIG), environ) as directory:
        written: Final = _stale_samples(Path(directory or ""))
        assert written.exists()
    assert not os.path.exists(directory or "")


@pytest.mark.usefixtures("unset_multiproc_dir")
def test_an_operators_dir_is_kept_when_the_supervisor_stops(tmp_path: Path) -> None:
    configured: Final = tmp_path / "multiproc"
    environ: Final = {"PROMETHEUS_MULTIPROC_DIR": str(configured)}
    with supervised_multiproc_dir(_config(tmp_path, PROMETHEUS_CONFIG), environ) as directory:
        assert directory == str(configured)
    assert configured.is_dir()


@pytest.mark.parametrize(
    "text",
    [
        "litellm_settings:\n  callbacks: [langfuse]\n",
        "litellm_settings:\n",
        "model_list: []\n",
        "- not a mapping\n",
        "litellm_settings: [unclosed\n",
    ],
)
def test_a_config_rust_records_nothing_for_leaves_the_dir_to_the_python_child(tmp_path: Path, text: str) -> None:
    configured: Final = tmp_path / "multiproc"
    stale: Final = _stale_samples(configured)
    environ: Final = {"PROMETHEUS_MULTIPROC_DIR": str(configured)}
    assert shared_multiproc_dir(_config(tmp_path, text), environ) is None
    assert environ == {"PROMETHEUS_MULTIPROC_DIR": str(configured)}
    assert stale.exists()


def test_no_config_file_prepares_nothing(tmp_path: Path) -> None:
    environ: Final[dict[str, str]] = {}
    assert shared_multiproc_dir(None, environ) is None
    assert shared_multiproc_dir(str(tmp_path / "missing.yaml"), environ) is None
    assert environ == {}


def test_both_children_are_handed_the_prepared_dir() -> None:
    private: Final = PlatformListener(InheritedFd(17), 45555, (17,))
    prepared: Final = python_spec(POSIX, ("python",), private, python_server(), "/tmp/multiproc")
    alone: Final = python_spec(POSIX, ("python",), private, python_server())
    assert prepared_prometheus_multiproc_dir(rust_forward_mode(prepared.env_overrides)) == "/tmp/multiproc"
    assert prepared_prometheus_multiproc_dir(rust_forward_mode(alone.env_overrides)) is None
    assert "PROMETHEUS_MULTIPROC_DIR" not in rust_spec(POSIX, "gateway", 45555, python_server()).env_overrides


@POSIX_ONLY
@pytest.mark.usefixtures("unset_multiproc_dir")
def test_supervise_prepares_the_dir_once_before_either_child_is_spawned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts: Final = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / POSIX.gateway_name).write_text("#!/bin/sh\nexit 0\n")
    (scripts / POSIX.gateway_name).chmod(0o755)
    configured: Final = tmp_path / "multiproc"
    stale: Final = _stale_samples(configured)
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(configured))
    spawned: Final[list[tuple[str | None, str | None, bool]]] = []

    async def run(
        platform: Platform,
        binary: str,
        command: Sequence[str],
        server: PythonServer,
        prometheus_multiproc_dir: str | None = None,
    ) -> int:
        private: Final = PlatformListener(InheritedFd(17), 45555, (17,))
        for spec in (
            python_spec(platform, command, private, server, prometheus_multiproc_dir),
            rust_spec(platform, binary, private.port, server),
        ):
            inherited: Final = {**os.environ, **spec.env_overrides}
            spawned.append((inherited.get("PROMETHEUS_MULTIPROC_DIR"), prometheus_multiproc_dir, stale.exists()))
        return 0

    monkeypatch.setattr(supervisor, "run", run)
    server: Final = python_server(config_path=_config(tmp_path, PROMETHEUS_CONFIG))
    assert supervisor.supervise(server, ("python",), scripts_dir=str(scripts), platform=POSIX) == 0
    assert spawned == [(str(configured), str(configured), False)] * 2
