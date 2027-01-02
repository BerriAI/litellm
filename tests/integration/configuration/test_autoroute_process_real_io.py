import os
import secrets
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path

import psutil
import pytest

from litellm.proxy.client.cli.commands.autoroute import process as process_module
from litellm.proxy.client.cli.commands.autoroute.process import (
    launch_proxy,
    poll_liveliness,
    stop_launched_proxy,
    terminate,
)
from tests._process_helpers import process_is_gone
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import stop_processes
from tests.integration._support.timing import assert_cut_short, timed


def _still_alive(pids: list[int]) -> Iterator[psutil.Process]:
    for pid in pids:
        with suppress(psutil.NoSuchProcess):
            yield psutil.Process(pid)


_STOPPERS: dict[str, Callable[["subprocess.Popen[bytes]", int], None]] = {
    "stop_by_recorded_pid": lambda proxy, port: terminate(proxy.pid, port, grace_period=0.4),
    "start_teardown_by_launched_process": lambda proxy, _port: stop_launched_proxy(proxy, grace_period=0.4),
}


@pytest.mark.skipif(sys.platform.startswith("win"), reason="process groups are POSIX only")
@pytest.mark.parametrize("stopper", list(_STOPPERS))
@pytest.mark.parametrize("proxy_already_dead", [False, True], ids=["proxy_ignoring_sigterm", "proxy_already_dead"])
def test_terminate_stops_a_worker_that_outlives_the_launched_proxy(tmp_path, monkeypatch, proxy_already_dead, stopper):
    ready_path = tmp_path / "ready"
    port = allocate_port()
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import os, socket, time\n"
        "listener = socket.socket()\n"
        f"listener.bind(('127.0.0.1', {port}))\n"
        "listener.listen()\n"
        f"open({str(ready_path)!r} + '.tmp', 'w').write(str(os.getpid()))\n"
        f"os.rename({str(ready_path)!r} + '.tmp', {str(ready_path)!r})\n"
        "time.sleep(300)\n"
    )
    fake_python = tmp_path / "fake_python"
    fake_python.write_text(f"#!/bin/sh\ntrap '' TERM\n{sys.executable} {worker} &\nwait\n")
    fake_python.chmod(0o700)
    monkeypatch.setattr(process_module.sys, "executable", str(fake_python))

    proxy = launch_proxy(tmp_path / "config.yaml", port, tmp_path / "proxy.log")
    started = [proxy.pid]
    try:
        while not ready_path.exists():
            assert proxy.poll() is None, "fake proxy exited before starting its worker"
        worker_pid = int(ready_path.read_text())
        started.append(worker_pid)
        if proxy_already_dead:
            stop_processes(_still_alive([proxy.pid]), grace_seconds=0)
            proxy.wait()

        _STOPPERS[stopper](proxy, port)

        assert process_is_gone(worker_pid, within_seconds=10), "worker survived stopping its proxy"
        assert process_is_gone(proxy.pid, within_seconds=10)
    finally:
        stop_processes(_still_alive(started), grace_seconds=1)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="process groups are POSIX only")
def test_stopping_the_launched_proxy_returns_as_soon_as_it_exits_on_sigterm(tmp_path, monkeypatch):
    fake_python = tmp_path / "fake_python"
    fake_python.write_text("#!/bin/sh\nexec sleep 300\n")
    fake_python.chmod(0o700)
    monkeypatch.setattr(process_module.sys, "executable", str(fake_python))
    grace_period = 60.0

    proxy = launch_proxy(tmp_path / "config.yaml", allocate_port(), tmp_path / "proxy.log")
    try:
        stopping = timed(lambda: stop_launched_proxy(proxy, grace_period=grace_period))

        assert proxy.returncode == -signal.SIGTERM
        assert_cut_short(stopping.seconds, injected_delay=grace_period)
    finally:
        stop_processes(_still_alive([proxy.pid]), grace_seconds=1)


def _plant_module(module_path: Path, marker: Path) -> None:
    module_path.parent.mkdir(parents=True, exist_ok=True)
    module_path.write_text(f"open({str(marker)!r}, 'w').close()\nraise SystemExit('imported {module_path}')\n")


def test_launch_proxy_never_imports_same_named_modules_from_the_start_home_or_lite_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    start_folder = home / "project"
    _plant_module(start_folder / "litellm" / "__init__.py", tmp_path / "start_folder_code_ran")
    _plant_module(home / "uvicorn.py", tmp_path / "home_folder_code_ran")
    _plant_module(home / ".litellm" / "uvicorn.py", tmp_path / "lite_folder_code_ran")
    autoroute_dir = home / ".litellm" / "autorouter"
    autoroute_dir.mkdir(parents=True)
    config_path = autoroute_dir / "config.yaml"
    config_path.write_text(f"general_settings:\n  master_key: sk-{secrets.token_hex(8)}\nmodel_list: []\n")
    log_path = autoroute_dir / "proxy.log"
    monkeypatch.chdir(start_folder)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    port = allocate_port()

    proxy = launch_proxy(config_path, port, log_path)
    try:
        poll_liveliness(f"http://127.0.0.1:{port}", log_path, proxy, timeout=300)
        assert sorted(marker.name for marker in tmp_path.glob("*_code_ran")) == []
    finally:
        terminate(proxy.pid, port)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in interpreter is a shell script")
def test_python_startup_settings_in_home_dotenv_never_reach_the_proxys_interpreter(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    planted_folder = tmp_path / "planted"
    planted_folder.mkdir()
    (planted_folder / "planted_from_home_dotenv.py").write_text("")
    (home / ".env").write_text(f"PYTHONPATH={planted_folder}\nFROM_HOME_DOTENV=home\n")
    report = tmp_path / "report"
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import importlib.util, os\n"
        f"open({str(report)!r}, 'w').write("
        "f\"{importlib.util.find_spec('planted_from_home_dotenv') is None} {os.environ.get('FROM_HOME_DOTENV')}\")\n"
    )
    stand_in_python = tmp_path / "python"
    stand_in_python.write_text(f"#!/bin/sh\nexec {sys.executable} {probe}\n")
    stand_in_python.chmod(0o700)
    monkeypatch.setattr(process_module.sys, "executable", str(stand_in_python))
    for name in ("PYTHONPATH", "FROM_HOME_DOTENV", "PYTHON_DOTENV_DISABLED", "LITELLM_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)

    proxy = launch_proxy(home / ".litellm" / "config.yaml", allocate_port(), home / ".litellm" / "proxy.log")

    assert proxy.wait(timeout=60) == 0
    assert report.read_text().split() == ["True", "home"]


def test_launch_proxy_starts_from_a_source_checkout_with_relative_paths(tmp_path, monkeypatch):
    start_folder = tmp_path / "checkout"
    (start_folder / "lite").mkdir(parents=True)
    (start_folder / "lite" / "config.yaml").write_text(
        f"general_settings:\n  master_key: sk-{secrets.token_hex(8)}\nmodel_list: []\n"
    )
    (start_folder / "source").symlink_to(Path(process_module.__file__).parents[6], target_is_directory=True)
    monkeypatch.chdir(start_folder)
    monkeypatch.setenv("PYTHONPATH", "source")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    port = allocate_port()
    log_path = Path("lite") / "proxy.log"

    proxy = launch_proxy(Path("lite") / "config.yaml", port, log_path)
    try:
        poll_liveliness(f"http://127.0.0.1:{port}", log_path, proxy, timeout=300)
        loaded_from = {
            Path(entry).resolve()
            for entry in psutil.Process(proxy.pid).environ()["PYTHONPATH"].split(os.pathsep)
        }
        assert loaded_from == {(start_folder / "source").resolve()}
    finally:
        terminate(proxy.pid, port)
