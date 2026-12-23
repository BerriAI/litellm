"""Replace a Granian worker that exits once a worker has started, and stop when a worker fails its startup.

Granian either replaces every worker that exits or stops the whole server on the first exit. Replacing from boot
restarts workers that fail their startup, say from a config error, for minutes on end, so each worker reports in a
directory the main process created whether its startup finished or failed. The main process turns respawn on once
a worker has started with none exited and Granian not shutting down. A worker that fails its startup turns respawn back off before it exits, so
that exit stops the instance with exit code 1, as uvicorn's supervisor stops on a worker's startup failure.
Granian's own crash-loop check only catches a replacement that exits within 5.5 s of its spawn, which a LiteLLM
startup outlasts, so a replacement, a worker spawned after respawn turned on, that exits within 5.5 s after it
reported its startup also turns respawn off, unless Granian is shutting down. A worker dumping core counts as
exited, since the kernel keeps it until the core dump handler, such as apport, finishes, which can take longer than
5.5 s on a busy host. Thread workers and Windows keep
Granian's default of stopping on the first exit, since their workers share one process id or run as one worker.
"""

import asyncio
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Protocol
from uuid import uuid4

from litellm._logging import print_startup_message, print_startup_warning

STARTUP_REPORTS_ENV: Final = "LITELLM_GRANIAN_STARTUP_REPORTS_DIR"
REPLACEMENT_ENV: Final = "LITELLM_GRANIAN_REPLACEMENT_WORKER"
RESPAWN_ON_NOTICE: Final = "LiteLLM Proxy: a Granian worker started, so a worker that exits is now replaced"
STOP_WARNING: Final = "LiteLLM Proxy: a Granian worker failed its startup, so the proxy stops"
CRASH_LOOP_WARNING: Final = (
    "LiteLLM Proxy: a Granian worker died right after its startup, so the next worker exit stops the proxy"
)
_CRASH_LOOP_NS: Final = 5_500_000_000
_POLL_SECONDS: Final = 0.1
_ACKNOWLEDGE_POLLS: Final = 20
_STARTED: Final = "started-"
_FAILED: Final = "failed-"
_REPLACED: Final = "replaced-"


class GranianServer(Protocol):
    respawn_failed_workers: bool

    def serve(self) -> None: ...


def _report(name: str) -> Path | None:
    directory: Final = os.environ.get(STARTUP_REPORTS_ENV)
    if directory is None:
        return None
    report: Final = Path(directory, name)
    try:
        report.touch()
    except OSError:
        return None
    return report


def report_worker_started() -> None:
    prefix: Final = _REPLACED if REPLACEMENT_ENV in os.environ else _STARTED
    _ = _report(f"{prefix}{os.getpid()}-{time.monotonic_ns()}-{uuid4().hex}")


async def report_worker_failed() -> None:
    report: Final = _report(f"{_FAILED}{uuid4().hex}")
    if report is None:
        return
    for _ in range(_ACKNOWLEDGE_POLLS):
        if not report.exists():
            return
        await asyncio.sleep(_POLL_SECONDS)


def _dumping_core(pid: int, proc: Path) -> bool:
    try:
        status: Final = (proc / str(pid) / "status").read_bytes()
    except OSError:
        return False
    return b"CoreDumping:\t1" in status.splitlines()


def process_is_running(pid: int, proc: Path = Path("/proc")) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not _dumping_core(pid, proc)


def _exited_right_after_its_startup(report: Path, now_ns: int, worker_is_running: Callable[[int], bool]) -> bool:
    pid, started_ns, _ = report.name.removeprefix(_REPLACED).split("-")
    if now_ns - int(started_ns) <= _CRASH_LOOP_NS:
        return not worker_is_running(int(pid))
    report.unlink(missing_ok=True)
    return False


def _a_replacement_exited_right_after_its_startup(
    directory: Path, worker_is_running: Callable[[int], bool], clock: Callable[[], int]
) -> bool:
    now: Final = clock()
    return any(
        _exited_right_after_its_startup(report, now, worker_is_running) for report in directory.glob(f"{_REPLACED}*")
    )


def _failures(directory: Path) -> tuple[Path, ...]:
    return tuple(directory.glob(f"{_FAILED}*"))


def _acknowledge(failures: tuple[Path, ...]) -> None:
    for failure in failures:
        failure.unlink(missing_ok=True)


def _a_worker_started(
    directory: Path, a_worker_exited: Callable[[], bool], shutting_down: Callable[[], bool], stopped: threading.Event
) -> bool:
    while not stopped.wait(_POLL_SECONDS):
        if _failures(directory) or a_worker_exited() or shutting_down():
            return False
        if any(directory.glob(f"{_STARTED}*")):
            return True
    return False


def _stopped_after_a_failure(turn_respawn: Callable[[bool], None], directory: Path) -> bool:
    failures: Final = _failures(directory)
    if not failures:
        return False
    turn_respawn(False)
    _acknowledge(failures)
    print_startup_warning(f"{STOP_WARNING}\n")
    return True


def _replace_until_a_startup_fails(
    turn_respawn: Callable[[bool], None],
    directory: Path,
    shutting_down: Callable[[], bool],
    worker_is_running: Callable[[int], bool],
    clock: Callable[[], int],
    stopped: threading.Event,
) -> None:
    os.environ[REPLACEMENT_ENV] = "1"
    turn_respawn(True)
    print_startup_message(RESPAWN_ON_NOTICE)
    while not stopped.wait(_POLL_SECONDS):
        if _stopped_after_a_failure(turn_respawn, directory):
            return
        if not shutting_down() and _a_replacement_exited_right_after_its_startup(directory, worker_is_running, clock):
            turn_respawn(False)
            print_startup_warning(f"{CRASH_LOOP_WARNING}\n")
            return


def _supervise(
    turn_respawn: Callable[[bool], None],
    directory: Path,
    a_worker_exited: Callable[[], bool],
    shutting_down: Callable[[], bool],
    worker_is_running: Callable[[int], bool],
    clock: Callable[[], int],
    stopped: threading.Event,
) -> None:
    if _a_worker_started(directory, a_worker_exited, shutting_down, stopped):
        _replace_until_a_startup_fails(turn_respawn, directory, shutting_down, worker_is_running, clock, stopped)
    while not stopped.wait(_POLL_SECONDS):
        _acknowledge(_failures(directory))


@contextmanager
def respawn_after_startup(
    turn_respawn: Callable[[bool], None],
    a_worker_exited: Callable[[], bool],
    shutting_down: Callable[[], bool],
    worker_is_running: Callable[[int], bool] = process_is_running,
    temp_root: str | None = None,
    clock: Callable[[], int] = time.monotonic_ns,
) -> Generator[None, None, None]:
    try:
        directory: Final = Path(tempfile.mkdtemp(prefix="litellm_granian_startup_", dir=temp_root))
    except FileNotFoundError:
        print_startup_warning("LiteLLM: no usable temp directory, so Granian stops every worker when one exits\n")
        yield
        return
    os.environ[STARTUP_REPORTS_ENV] = str(directory)
    stopped: Final = threading.Event()
    watcher: Final = threading.Thread(
        target=_supervise,
        args=(turn_respawn, directory, a_worker_exited, shutting_down, worker_is_running, clock, stopped),
        name="granian-respawn",
        daemon=True,
    )
    watcher.start()
    try:
        yield
    finally:
        stopped.set()
        watcher.join()
        _ = os.environ.pop(STARTUP_REPORTS_ENV, None)
        _ = os.environ.pop(REPLACEMENT_ENV, None)
        shutil.rmtree(directory, ignore_errors=True)


def serve_replacing_dead_workers(
    server: GranianServer,
    process_workers: bool,
    start_reaper: Callable[[], object],
    worker_is_running: Callable[[int], bool] = process_is_running,
) -> None:
    if not process_workers or os.name == "nt":
        server.serve()
        return
    start_reaper()

    def turn_respawn(enabled: bool) -> None:
        server.respawn_failed_workers = enabled

    def a_worker_exited() -> bool:
        return bool(getattr(server, "interrupt_children", ()))

    def shutting_down() -> bool:
        return bool(getattr(server, "interrupt_signal", False))

    with respawn_after_startup(turn_respawn, a_worker_exited, shutting_down, worker_is_running):
        server.serve()
