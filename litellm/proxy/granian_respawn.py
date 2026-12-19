"""Replace a Granian worker that exits once a worker has started, and stop when a worker fails its startup.

Granian either replaces every worker that exits or stops the whole server on the first exit. Replacing from boot
restarts workers that fail their startup, say from a config error, for minutes on end, so each worker reports in a
directory the main process created whether its startup finished or failed. The main process turns respawn on once
a worker has started with none exited. A worker that fails its startup turns respawn back off before it exits, so
that exit stops the instance with exit code 1, as uvicorn's supervisor stops on a worker's startup failure.
"""

import asyncio
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Protocol
from uuid import uuid4

from litellm._logging import print_startup_message, print_startup_warning

STARTUP_REPORTS_ENV: Final = "LITELLM_GRANIAN_STARTUP_REPORTS_DIR"
RESPAWN_ON_NOTICE: Final = "LiteLLM Proxy: a Granian worker started, so a worker that exits is now replaced"
STOP_WARNING: Final = "LiteLLM Proxy: a Granian worker failed its startup, so the proxy stops"
_POLL_SECONDS: Final = 0.1
_ACKNOWLEDGE_POLLS: Final = 20
_STARTED: Final = "started-"
_FAILED: Final = "failed-"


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
    _ = _report(f"{_STARTED}{uuid4().hex}")


async def report_worker_failed() -> None:
    report: Final = _report(f"{_FAILED}{uuid4().hex}")
    if report is None:
        return
    for _ in range(_ACKNOWLEDGE_POLLS):
        if not report.exists():
            return
        await asyncio.sleep(_POLL_SECONDS)


def _failures(directory: Path) -> tuple[Path, ...]:
    return tuple(directory.glob(f"{_FAILED}*"))


def _acknowledge(failures: tuple[Path, ...]) -> None:
    for failure in failures:
        failure.unlink(missing_ok=True)


def _a_worker_started(directory: Path, a_worker_exited: Callable[[], bool], stopped: threading.Event) -> bool:
    while not stopped.wait(_POLL_SECONDS):
        if _failures(directory) or a_worker_exited():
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
    turn_respawn: Callable[[bool], None], directory: Path, stopped: threading.Event
) -> None:
    turn_respawn(True)
    print_startup_message(RESPAWN_ON_NOTICE)
    while not stopped.wait(_POLL_SECONDS):
        if _stopped_after_a_failure(turn_respawn, directory):
            return


def _supervise(
    turn_respawn: Callable[[bool], None],
    directory: Path,
    a_worker_exited: Callable[[], bool],
    stopped: threading.Event,
) -> None:
    if _a_worker_started(directory, a_worker_exited, stopped):
        _replace_until_a_startup_fails(turn_respawn, directory, stopped)
    while not stopped.wait(_POLL_SECONDS):
        _acknowledge(_failures(directory))


@contextmanager
def respawn_after_startup(
    turn_respawn: Callable[[bool], None],
    a_worker_exited: Callable[[], bool],
    temp_root: str | None = None,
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
        args=(turn_respawn, directory, a_worker_exited, stopped),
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
        shutil.rmtree(directory, ignore_errors=True)


def serve_replacing_dead_workers(
    server: GranianServer, process_workers: bool, start_reaper: Callable[[], object]
) -> None:
    if process_workers:
        start_reaper()

    def turn_respawn(enabled: bool) -> None:
        server.respawn_failed_workers = enabled

    def a_worker_exited() -> bool:
        return bool(getattr(server, "interrupt_children", ()))

    with respawn_after_startup(turn_respawn, a_worker_exited):
        server.serve()
