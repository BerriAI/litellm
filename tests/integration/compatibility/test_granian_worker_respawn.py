import datetime as dt
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Generator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Final

import httpx2 as httpx
import psutil
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from litellm.proxy.granian_respawn import (
    CRASH_LOOP_WARNING,
    RESPAWN_ON_NOTICE,
    STOP_WARNING,
    UNREPORTED_STARTUPS_WARNING,
)
from tests._master_key import MASTER_KEY
from tests._wait_helpers import wait_until
from tests.integration._support.budget import readiness_seconds
from tests.integration._support.database import scratch_database
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import (
    kill_stray_process,
    paused,
    send_signal,
    stop_child,
    stop_process_group,
)

WORKERS: Final = 2
CRASH_HANDLER_SECONDS: Final = 180
GRANIAN_EVENTS: Final = (
    "Respawning worker-",
    "Unexpected exit from worker-",
    "panicked at",
    "LiteLLM Proxy: a Granian worker",
)
MASTER_KEY_CONFIG: Final = "general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n"
CALLBACK_TYPO_CONFIG: Final = "litellm_settings:\n  callbacks: custom_callbacks_typo.proxy_handler_instance\n"
STARTUP_SWITCH_CONFIG: Final = "litellm_settings:\n  callbacks: startup_switch.proxy_handler_instance\n"
FAILS_ONCE_BROKEN_CALLBACK: Final = """\
import sys
import time
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger

if (Path(__file__).parent / "broken").exists():
    time.sleep(7)
    {failure}("the config broke after the workers started")

proxy_handler_instance = CustomLogger()
"""
KILLED_DURING_STARTUP_ONCE_BROKEN_CALLBACK: Final = """\
import os
import signal
import time
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger

if (Path(__file__).parent / "broken").exists():
    time.sleep(7)
    os.kill(os.getpid(), signal.SIGKILL)

proxy_handler_instance = CustomLogger()
"""
BACKGROUND_PROCESS_CALLBACK: Final = """\
import subprocess

from litellm.integrations.custom_logger import CustomLogger

subprocess.run(["sh", "-c", "sleep 5 </dev/null >/dev/null 2>&1 &"], check=True)
proxy_handler_instance = CustomLogger()
"""
SLOW_START_CALLBACK: Final = """\
import time

from litellm.integrations.custom_logger import CustomLogger

time.sleep(7)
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
    directory: Path,
    port: int,
    log: Path,
    database_url: str | None,
    config: str = MASTER_KEY_CONFIG,
    extra_args: tuple[str, ...] = (),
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
                *extra_args,
            ],
            env={**inherited, **database, "LITELLM_MASTER_KEY": MASTER_KEY},
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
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


def _is_sleep(process: psutil.Process) -> bool:
    with suppress(psutil.NoSuchProcess):
        return process.name() == "sleep"
    return False


def _sleep_children(supervisor: psutil.Process) -> frozenset[int]:
    with suppress(psutil.NoSuchProcess):
        return frozenset(child.pid for child in supervisor.children() if _is_sleep(child))
    return frozenset()


def _recorded_pid(path: Path) -> int | None:
    with suppress(FileNotFoundError, ValueError):
        return int(path.read_text())
    return None


def _console(log: Path) -> str:
    return log.read_text(errors="replace")


def _started_workers(log: Path) -> int:
    return _console(log).count("Started worker-")


def _granian_events(log: Path) -> str:
    return "\n".join(line for line in _console(log).splitlines() if any(event in line for event in GRANIAN_EVENTS))


@contextmanager
def _granian_events_on_failure(log: Path) -> Generator[None, None, None]:
    try:
        yield
    except BaseException as failure:
        console: Final = _console(log)
        failure.add_note(
            f"{console.count('Respawning worker-')} respawns, "
            f"crash-loop warning printed: {CRASH_LOOP_WARNING in console}\n"
            f"Granian worker events in {log}:\n{_granian_events(log)}\n{console[-4000:]}"
        )
        raise


def _serves(port: int, scheme: str = "http") -> bool:
    try:
        return httpx.get(f"{scheme}://127.0.0.1:{port}/health/liveliness", timeout=2, verify=False).status_code == 200
    except httpx.HTTPError:
        return False


def _wait_until_serving(log: Path, port: int, started: int, scheme: str = "http") -> None:
    wait_until(
        lambda: _started_workers(log) == started and _serves(port, scheme),
        message=f"{started} Granian worker starts and the proxy serving",
        timeout_s=300,
        interval_s=0.5,
    )


def _wait_until_replacing_workers(log: Path, port: int, scheme: str = "http") -> None:
    _wait_until_serving(log, port, started=WORKERS, scheme=scheme)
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

        assert stop_child(proxy, grace_seconds=60) == 0
        assert CRASH_LOOP_WARNING not in _console(log)
    finally:
        stop_process_group(proxy, 10)


def test_granian_stops_the_query_engine_a_killed_worker_leaves_behind(tmp_path: Path) -> None:
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    with scratch_database("granian_reaper") as database_url, ExitStack() as cleanup:
        proxy: Final = _start_proxy(tmp_path, port, log, database_url)
        _ = cleanup.callback(stop_process_group, proxy, 10)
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
        stop_process_group(proxy, 10)
    assert proxy.returncode == 1
    assert "Respawning worker" not in _console(log)


@pytest.mark.parametrize("failure", ["raise RuntimeError", "sys.exit"])
def test_granian_stops_when_a_replacement_fails_its_startup(tmp_path: Path, failure: str) -> None:
    _ = (tmp_path / "startup_switch.py").write_text(FAILS_ONCE_BROKEN_CALLBACK.format(failure=failure))
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG)
    try:
        _wait_until_replacing_workers(log, port)
        (tmp_path / "broken").touch()
        kill_stray_process(min(_worker_pids(psutil.Process(proxy.pid))))
        wait_until(
            lambda: proxy.poll() is not None,
            message="the proxy exiting after the replacement failed its startup",
            timeout_s=120,
            interval_s=0.5,
        )
    finally:
        stop_process_group(proxy, 10)
    assert proxy.returncode == 1
    assert _console(log).count("Respawning worker-") == 1
    assert STOP_WARNING in _console(log)


def test_granian_stops_when_a_replacement_fails_its_startup_after_the_startup_reports_were_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp: Final = tmp_path / "tmp"
    temp.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp))
    _ = (tmp_path / "startup_switch.py").write_text(FAILS_ONCE_BROKEN_CALLBACK.format(failure="raise RuntimeError"))
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG)
    try:
        _wait_until_replacing_workers(log, port)
        (reports,) = temp.glob("litellm_granian_startup_*")
        shutil.rmtree(reports)
        (tmp_path / "broken").touch()
        kill_stray_process(min(_worker_pids(psutil.Process(proxy.pid))))
        wait_until(
            lambda: proxy.poll() is not None,
            message="the proxy exiting after the replacement failed its startup",
            timeout_s=120,
            interval_s=0.5,
        )
    finally:
        stop_process_group(proxy, 10)
    assert proxy.returncode == 1
    assert _console(log).count("Respawning worker-") == 1
    assert STOP_WARNING in _console(log)


def test_granian_stops_once_replacements_keep_getting_killed_before_their_startup_finishes(tmp_path: Path) -> None:
    _ = (tmp_path / "startup_switch.py").write_text(KILLED_DURING_STARTUP_ONCE_BROKEN_CALLBACK)
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG)
    try:
        _wait_until_replacing_workers(log, port)
        (tmp_path / "broken").touch()
        kill_stray_process(min(_worker_pids(psutil.Process(proxy.pid))))
        wait_until(
            lambda: proxy.poll() is not None,
            message="the proxy exiting once replacements kept getting killed before their startup finished",
            timeout_s=180,
            interval_s=0.5,
        )
    finally:
        stop_process_group(proxy, 10)
    assert proxy.returncode == 1
    assert UNREPORTED_STARTUPS_WARNING in _console(log)
    assert _console(log).count("Respawning worker-") == 3


def test_granian_keeps_replacing_workers_after_a_reload_right_after_a_replacement_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp: Final = tmp_path / "tmp"
    temp.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp))
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None)
    supervisor: Final = psutil.Process(proxy.pid)
    try:
        _wait_until_replacing_workers(log, port)
        (reports,) = temp.glob("litellm_granian_startup_*")
        kill_stray_process(min(_worker_pids(supervisor)))
        wait_until(
            lambda: any(reports.glob("replaced-*")),
            message="the replacement reporting its startup",
            timeout_s=120,
            interval_s=0.05,
        )
        send_signal(proxy, signal.SIGHUP)
        wait_until(
            lambda: _console(log).count("Stopped old worker-") == WORKERS,
            message="the reload stopping every old worker",
            timeout_s=300,
            interval_s=0.5,
        )
        _wait_until_serving(log, port, started=2 * WORKERS + 1)
        wait_until(
            lambda: not any(reports.glob("replaced-*")),
            message="every worker running more than 5.5 s past its startup",
            timeout_s=60,
            interval_s=0.5,
        )
        kill_stray_process(min(_worker_pids(supervisor)))
        _wait_until_serving(log, port, started=2 * WORKERS + 2)
        assert proxy.poll() is None
    finally:
        stop_process_group(proxy, 10)
    assert CRASH_LOOP_WARNING not in _console(log)


def test_granian_reaps_a_background_process_a_worker_left_behind_once_it_exits(tmp_path: Path) -> None:
    _ = (tmp_path / "startup_switch.py").write_text(BACKGROUND_PROCESS_CALLBACK)
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG)
    try:
        supervisor: Final = psutil.Process(proxy.pid)
        wait_until(
            lambda: bool(_sleep_children(supervisor)),
            message="the proxy adopting the background process a worker started",
            timeout_s=300,
            interval_s=0.1,
        )
        wait_until(
            lambda: not _sleep_children(supervisor),
            message="the proxy reaping the background process once it exited",
            timeout_s=60,
            interval_s=0.5,
        )
        assert proxy.poll() is None, f"the proxy exited with {proxy.returncode}"
        _wait_until_serving(log, port, started=WORKERS)
    finally:
        stop_process_group(proxy, 10)


def _write_tls_identity(directory: Path) -> None:
    directory.mkdir()
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    cert: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc))
        .not_valid_after(dt.datetime(2036, 1, 1, tzinfo=dt.timezone.utc))
        .sign(key, hashes.SHA256())
    )
    _ = (directory / "tls.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    _ = (directory / "tls.key").write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )


def _mount_tls_secret(certs: Path) -> None:
    certs.mkdir()
    _write_tls_identity(certs / "..v1")
    (certs / "..data").symlink_to("..v1")
    (certs / "tls.crt").symlink_to("..data/tls.crt")
    (certs / "tls.key").symlink_to("..data/tls.key")


def _rotate_tls_secret(certs: Path) -> None:
    _write_tls_identity(certs / "..v2")
    (certs / "..data_tmp").symlink_to("..v2")
    _ = (certs / "..data_tmp").replace(certs / "..data")
    shutil.rmtree(certs / "..v1")


def test_granian_stops_once_replacements_exit_right_after_their_startup(tmp_path: Path) -> None:
    _ = (tmp_path / "startup_switch.py").write_text(SLOW_START_CALLBACK)
    certs: Final = tmp_path / "certs"
    _mount_tls_secret(certs)
    port: Final = allocate_port()
    log: Final = tmp_path / "proxy.log"
    tls: Final = ("--ssl_certfile_path", str(certs / "tls.crt"), "--ssl_keyfile_path", str(certs / "tls.key"))
    proxy: Final = _start_proxy(tmp_path, port, log, database_url=None, config=STARTUP_SWITCH_CONFIG, extra_args=tls)
    with _granian_events_on_failure(log):
        try:
            _wait_until_replacing_workers(log, port, scheme="https")
            _rotate_tls_secret(certs)
            kill_stray_process(min(_worker_pids(psutil.Process(proxy.pid))))
            wait_until(
                lambda: proxy.poll() is not None,
                message="the proxy exiting once replacements kept exiting right after their startup",
                timeout_s=readiness_seconds(1) + CRASH_HANDLER_SECONDS,
                interval_s=0.5,
            )
        finally:
            stop_process_group(proxy, 10)
        assert proxy.returncode == 1
        assert CRASH_LOOP_WARNING in _console(log)
        assert _console(log).count("Respawning worker-") <= 2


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
        stop_process_group(proxy, 10)
