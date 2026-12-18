import sys
from collections.abc import Iterator
from contextlib import suppress

import psutil
import pytest

from litellm.proxy.client.cli.commands.autoroute import process as process_module
from litellm.proxy.client.cli.commands.autoroute.process import launch_proxy, poll_liveliness, terminate
from tests._process_helpers import process_is_gone
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import stop_processes


def _still_alive(pids: list[int]) -> Iterator[psutil.Process]:
    for pid in pids:
        with suppress(psutil.NoSuchProcess):
            yield psutil.Process(pid)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="process groups are POSIX only")
@pytest.mark.parametrize("proxy_already_dead", [False, True], ids=["proxy_ignoring_sigterm", "proxy_already_dead"])
def test_terminate_stops_a_worker_that_outlives_the_launched_proxy(tmp_path, monkeypatch, proxy_already_dead):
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

        terminate(proxy.pid, port, grace_period=0.4)

        assert process_is_gone(worker_pid, within_seconds=10), "worker survived terminate() of its proxy"
        assert process_is_gone(proxy.pid, within_seconds=10)
    finally:
        stop_processes(_still_alive(started), grace_seconds=1)


def test_launch_proxy_boots_the_real_proxy_when_started_from_a_folder_that_shadows_litellm(tmp_path, monkeypatch):
    start_folder = tmp_path / "project"
    (start_folder / "litellm").mkdir(parents=True)
    marker = tmp_path / "start_folder_code_ran"
    (start_folder / "litellm" / "__init__.py").write_text(
        f"open({str(marker)!r}, 'w').close()\nraise SystemExit('imported litellm from the start folder')\n"
    )
    config_path = tmp_path / "autorouter" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text("model_list: []\n")
    log_path = config_path.parent / "proxy.log"
    monkeypatch.chdir(start_folder)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    port = allocate_port()

    proxy = launch_proxy(config_path, port, log_path)
    try:
        poll_liveliness(f"http://127.0.0.1:{port}", log_path, proxy, timeout=300)
        assert not marker.exists(), "the proxy imported litellm from the folder lite was started in"
    finally:
        terminate(proxy.pid, port)
