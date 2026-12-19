import os
import subprocess
import sys
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Final

import httpx
import psutil

from litellm.proxy.granian_respawn import RESPAWN_ON_NOTICE, RETRY_WARNING, STOP_WARNING
from tests._master_key import MASTER_KEY
from tests._wait_helpers import wait_until
from tests.integration._support.database import scratch_database
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import kill_stray_process, paused, stop_child

WORKERS: Final = 2
MASTER_KEY_CONFIG: Final = "general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n"
CALLBACK_TYPO_CONFIG: Final = "litellm_settings:\n  callbacks: custom_callbacks_typo.proxy_handler_instance\n"
STARTUP_SWITCH_CONFIG: Final = "litellm_settings:\n  callbacks: startup_switch.proxy_handler_instance\n"
FAILS_ONCE_BROKEN_CALLBACK: Final = """\
import os
import time
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger

here = Path(__file__).parent
if (here / "broken").exists():
    time.sleep(7)
    raise RuntimeError("the config broke after the workers started")
(here / f"loaded-{os.getpid()}").touch()

proxy_handler_instance = CustomLogger()
"""
ONE_WORKER_STARTS_LATE_CALLBACK: Final = """\
import os
import time
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger

here = Path(__file__).parent


def claim(name):
    try:
        claimed = os.open(here / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(claimed, str(os.getpid()).encode())
    os.close(claimed)
    return True


if not claim("serving_worker") and claim("late_worker"):
    while not (here / "finish_startup").exists():
        time.sleep(0.1)

proxy_handler_instance = CustomLogger()
"""


def _start_proxy(
    directory: Path, port: int, log: Path, database_url: str | None, config: str = MASTER_KEY_CONFIG
) -> subprocess.Popen[bytes]:
    config_path: Final = directory / "config.yaml"
    config_path.write_text(config)
    inherited: Final = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    database: Final = {} if database_url is None else {"DATABASE_URL": database_url}
    with log.open("wb") as sink:
        return subprocess.Popen(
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
                *(() if database_url is None else ("--use_prisma_db_push",)),
            ],
            env={**inherited, **database, "LITELLM_MASTER_KEY": MASTER_KEY},
            stdout=sink,
            stderr=subprocess.STDOUT,
        )


def _is_live_worker(supervisor: psutil.Process, child: psutil.Process) -> bool:
    with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
        return child.status() != psutil.STATUS_ZOMBIE and child.cmdline() == supervisor.cmdline()
    return False


def _worker_pids(supervisor: psutil.Process) -> frozenset[int]:
    return frozenset(child.pid for child in supervisor.children() if _is_live_worker(supervisor, child))


def _query_engine_pids(worker: psutil.Process) -> frozenset[int]:
    with suppress(psutil.NoSuchProcess):
        return frozenset(child.pid for child in worker.children() if child.name().startswith("query-engine"))
    return frozenset()


def _recorded_pid(path: Path) -> int | None:
    with suppress(FileNotFoundError, ValueError):
        return int(path.read_text())
    return None


def _console(log: Path) -> str:
    return log.read_text(errors="replace")


def _started_workers(log: Path) -> int:
    return _console(log).count("Started worker-")


def _serves(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health/liveliness", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def _wait_until_serving(log: Path, port: int, started: int) -> None:
    wait_until(
        lambda: _started_workers(log) == started and _serves(port),
        message=f"{started} Granian worker starts and the proxy serving",
        timeout_s=300,
        interval_s=0.5,
    )


def _wait_until_replacing_workers(log: Path, port: int) -> None:
    _wait_until_serving(log, port, started=WORKERS)
    wait_until(
        lambda: RESPAWN_ON_NOTICE in _console(log),
        message="the proxy saying a worker that exits is now replaced",
        timeout_s=30,
        interval_s=0.1,
    )


def test_granian_replaces_each_killed_worker_and_the_replacement_serves(tmp_path: Path) -> None:
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None)
    try:
        supervisor: Final = psutil.Process(proxy.pid)
        _wait_until_replacing_workers(log, port)
        first, second = sorted(_worker_pids(supervisor))

        kill_stray_process(first)
        wait_until(
            lambda: proxy.poll() is not None or _started_workers(log) == WORKERS + 1,
            message="Granian either exited or started a replacement for the killed worker",
            timeout_s=180,
            interval_s=0.25,
        )
        assert proxy.poll() is None, f"the proxy exited with {proxy.returncode} after one worker was killed"

        with paused(proxy):
            kill_stray_process(second)
            wait_until(lambda: _serves(port), message="the replacement worker serves", timeout_s=30, interval_s=0.1)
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


def test_granian_stops_the_query_engine_a_killed_worker_leaves_behind(tmp_path: Path) -> None:
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    with scratch_database("granian_reaper") as database_url, ExitStack() as cleanup:
        proxy: Final = _start_proxy(tmp_path, port, log, database_url)
        _ = cleanup.callback(stop_child, proxy)
        _wait_until_replacing_workers(log, port)
        worker: Final = psutil.Process(min(_worker_pids(psutil.Process(proxy.pid))))
        engines: Final = _query_engine_pids(worker)
        assert engines, f"worker {worker.pid} started no Prisma query engine"
        for engine in engines:
            _ = cleanup.callback(kill_stray_process, engine)

        kill_stray_process(worker.pid)
        wait_until(
            lambda: not any(psutil.pid_exists(engine) for engine in engines),
            message="the killed worker's Prisma query engine exited",
            timeout_s=60,
            interval_s=0.5,
        )
        _wait_until_serving(log, port, started=WORKERS + 1)


def test_granian_stops_instead_of_retrying_workers_that_fail_their_startup(tmp_path: Path) -> None:
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, allocate_port(), log, database_url=None, config=CALLBACK_TYPO_CONFIG)
    try:
        wait_until(
            lambda: proxy.poll() is not None,
            message="the proxy exiting after its workers failed their startup",
            timeout_s=300,
            interval_s=0.5,
        )
    finally:
        stop_child(proxy)
    assert proxy.returncode == 1
    assert "Respawning worker" not in _console(log)


def test_granian_retries_a_replacement_that_fails_its_startup_while_another_worker_serves(tmp_path: Path) -> None:
    _ = (tmp_path / "startup_switch.py").write_text(FAILS_ONCE_BROKEN_CALLBACK)
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG)
    try:
        _wait_until_replacing_workers(log, port)
        (tmp_path / "broken").touch()
        kill_stray_process(min(_worker_pids(psutil.Process(proxy.pid))))
        wait_until(
            lambda: proxy.poll() is not None or RETRY_WARNING in _console(log),
            message="the proxy exiting or retrying the replacement that failed its startup",
            timeout_s=120,
            interval_s=0.5,
        )
        assert proxy.poll() is None, f"the proxy exited with {proxy.returncode} while another worker served"
        assert _serves(port)

        (tmp_path / "broken").unlink()
        wait_until(
            lambda: proxy.poll() is not None or len(tuple(tmp_path.glob("loaded-*"))) == WORKERS + 1,
            message="the proxy exiting or a retried replacement finishing its startup",
            timeout_s=180,
            interval_s=0.5,
        )
        assert proxy.poll() is None, f"the proxy exited with {proxy.returncode} before the replacement started"
        _wait_until_serving(log, port, started=_started_workers(log))
    finally:
        stop_child(proxy)


def test_granian_stops_when_replacements_fail_their_startup_and_no_started_worker_runs(tmp_path: Path) -> None:
    _ = (tmp_path / "startup_switch.py").write_text(FAILS_ONCE_BROKEN_CALLBACK)
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG)
    try:
        _wait_until_replacing_workers(log, port)
        (tmp_path / "broken").touch()
        with paused(proxy):
            for worker in _worker_pids(psutil.Process(proxy.pid)):
                kill_stray_process(worker)
        wait_until(
            lambda: proxy.poll() is not None,
            message="the proxy exiting after every replacement failed its startup",
            timeout_s=120,
            interval_s=0.5,
        )
    finally:
        stop_child(proxy)
    assert proxy.returncode == 1
    assert STOP_WARNING in _console(log)


def test_granian_replaces_a_worker_that_dies_while_another_is_still_starting(tmp_path: Path) -> None:
    _ = (tmp_path / "startup_switch.py").write_text(ONE_WORKER_STARTS_LATE_CALLBACK)
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG)
    try:
        wait_until(
            lambda: RESPAWN_ON_NOTICE in _console(log) and _recorded_pid(tmp_path / "late_worker") is not None,
            message="one worker serving while the other is still starting",
            timeout_s=300,
            interval_s=0.5,
        )
        serving: Final = _recorded_pid(tmp_path / "serving_worker")
        assert serving is not None
        started_before_the_kill: Final = _started_workers(log)
        kill_stray_process(serving)
        wait_until(
            lambda: (
                proxy.poll() is not None or (_started_workers(log) == started_before_the_kill + 1 and _serves(port))
            ),
            message="Granian either exited or a replacement serves while the other worker still starts",
            timeout_s=180,
            interval_s=0.5,
        )
        assert proxy.poll() is None, f"the proxy exited with {proxy.returncode} after the serving worker died"

        (tmp_path / "finish_startup").touch()
        _wait_until_serving(log, port, started=started_before_the_kill + 2)
        assert proxy.poll() is None
    finally:
        stop_child(proxy)
