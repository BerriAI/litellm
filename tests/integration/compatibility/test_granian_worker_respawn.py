import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import Final

import httpx
import psutil

from tests._master_key import MASTER_KEY
from tests._wait_helpers import wait_until
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import kill_stray_process, stop_child

WORKERS: Final = 2


def _is_live_worker(supervisor: psutil.Process, child: psutil.Process) -> bool:
    with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
        return child.status() != psutil.STATUS_ZOMBIE and child.cmdline() == supervisor.cmdline()
    return False


def _worker_pids(supervisor: psutil.Process) -> frozenset[int]:
    return frozenset(child.pid for child in supervisor.children() if _is_live_worker(supervisor, child))


def _started_workers(log: Path) -> int:
    return log.read_text(errors="replace").count("Started worker-")


def _serves(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health/liveliness", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def test_granian_replaces_each_killed_worker_and_the_replacement_serves(tmp_path: Path) -> None:
    port: Final = allocate_port()
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text("general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n")
    log: Final = tmp_path / "proxy.log"
    with log.open("wb") as sink:
        proxy: Final = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-m",
                "litellm.proxy.proxy_cli",
                "--config",
                str(config_path),
                "--run_granian",
                "--num_workers",
                str(WORKERS),
                "--port",
                str(port),
            ],
            env={**{k: v for k, v in os.environ.items() if k != "DATABASE_URL"}, "LITELLM_MASTER_KEY": MASTER_KEY},
            stdout=sink,
            stderr=subprocess.STDOUT,
        )
    try:
        supervisor: Final = psutil.Process(proxy.pid)
        wait_until(
            lambda: _started_workers(log) == WORKERS and _serves(port),
            message=f"{WORKERS} Granian workers serving",
            timeout_s=180,
            interval_s=0.5,
        )
        first, second = sorted(_worker_pids(supervisor))

        kill_stray_process(first)
        wait_until(
            lambda: proxy.poll() is not None or _started_workers(log) == WORKERS + 1,
            message="Granian either exited or started a replacement for the killed worker",
            timeout_s=180,
            interval_s=0.25,
        )
        assert proxy.poll() is None, f"the proxy exited with {proxy.returncode} after one worker was killed"

        kill_stray_process(second)
        wait_until(lambda: _serves(port), message="the replacement worker serves", timeout_s=30, interval_s=0.1)
        assert _started_workers(log) == WORKERS + 1, "a request was answered before the replacement could serve it"
        wait_until(
            lambda: proxy.poll() is not None or _started_workers(log) == WORKERS + 2,
            message="Granian either exited or replaced the second killed worker",
            timeout_s=180,
            interval_s=0.25,
        )
        assert proxy.poll() is None, f"the proxy exited with {proxy.returncode} after the second worker was killed"
        assert len(_worker_pids(supervisor)) == WORKERS
    finally:
        stop_child(proxy)
