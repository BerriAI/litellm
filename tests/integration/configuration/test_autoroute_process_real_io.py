import sys
from collections.abc import Iterator
from contextlib import suppress

import psutil
import pytest

from litellm.proxy.client.cli.commands.autoroute import process as process_module
from litellm.proxy.client.cli.commands.autoroute.process import launch_proxy, terminate
from tests._process_helpers import process_is_gone
from tests.integration._support.process import stop_processes


def _still_alive(pids: list[int]) -> Iterator[psutil.Process]:
    for pid in pids:
        with suppress(psutil.NoSuchProcess):
            yield psutil.Process(pid)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="process groups are POSIX only")
@pytest.mark.parametrize("proxy_already_dead", [False, True], ids=["proxy_ignoring_sigterm", "proxy_already_dead"])
def test_terminate_stops_a_worker_that_outlives_the_launched_proxy(tmp_path, monkeypatch, proxy_already_dead):
    worker_pid_path = tmp_path / "worker.pid"
    ready_path = tmp_path / "ready"
    fake_python = tmp_path / "fake_python"
    fake_python.write_text(
        f"#!/bin/sh\ntrap '' TERM\nsleep 300 &\necho $! > {worker_pid_path}\nmv {worker_pid_path} {ready_path}\nwait\n"
    )
    fake_python.chmod(0o700)
    monkeypatch.setattr(process_module.sys, "executable", str(fake_python))

    proxy = launch_proxy(tmp_path / "config.yaml", 4321, tmp_path / "proxy.log")
    started = [proxy.pid]
    try:
        while not ready_path.exists():
            assert proxy.poll() is None, "fake proxy exited before starting its worker"
        worker_pid = int(ready_path.read_text())
        started.append(worker_pid)
        if proxy_already_dead:
            stop_processes(_still_alive([proxy.pid]), grace_seconds=0)
            proxy.wait()

        terminate(proxy.pid, grace_period=0.4)

        assert process_is_gone(worker_pid, within_seconds=10), "worker survived terminate() of its proxy"
        assert process_is_gone(proxy.pid, within_seconds=10)
    finally:
        stop_processes(_still_alive(started), grace_seconds=1)
