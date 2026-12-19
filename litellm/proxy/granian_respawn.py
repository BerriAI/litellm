"""Replace a Granian worker that exits only while every worker's startup succeeds.

Granian either replaces every worker that exits or stops the whole server on the first exit. Replacing from boot
restarts workers that fail their startup, say from a config error, for minutes on end, so each worker reports in a
directory the main process created whether its startup finished or failed. The main process turns respawn on once
every worker has started with none exited, and back off before a worker that failed its startup exits, so that exit
stops the instance with exit code 1.
"""

import asyncio
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final
from uuid import uuid4

from litellm._logging import print_startup_message, print_startup_warning

STARTUP_REPORTS_ENV: Final = "LITELLM_GRANIAN_STARTUP_REPORTS_DIR"
_POLL_SECONDS: Final = 0.1
_ACKNOWLEDGE_POLLS: Final = 20
_STARTED: Final = "started-"
_FAILED: Final = "failed-"


def _report(outcome: str) -> Path | None:
    directory: Final = os.environ.get(STARTUP_REPORTS_ENV)
    if directory is None:
        return None
    report: Final = Path(directory, f"{outcome}{uuid4().hex}")
    try:
        report.touch()
    except OSError:
        return None
    return report


def report_worker_started() -> None:
    _ = _report(_STARTED)


async def report_worker_failed() -> None:
    report: Final = _report(_FAILED)
    if report is None:
        return
    for _ in range(_ACKNOWLEDGE_POLLS):
        if not report.exists():
            return
        await asyncio.sleep(_POLL_SECONDS)


def _turn_off_on_failure(turn_respawn: Callable[[bool], None], directory: Path) -> bool:
    failures: Final = tuple(directory.glob(f"{_FAILED}*"))
    if not failures:
        return False
    turn_respawn(False)
    for failure in failures:
        failure.unlink(missing_ok=True)
    return True


def _every_worker_started(
    turn_respawn: Callable[[bool], None],
    directory: Path,
    workers: Callable[[], int],
    a_worker_exited: Callable[[], bool],
    stopped: threading.Event,
) -> bool:
    while not stopped.wait(_POLL_SECONDS):
        if _turn_off_on_failure(turn_respawn, directory) or a_worker_exited():
            return False
        if sum(1 for _ in directory.glob(f"{_STARTED}*")) >= workers():
            return True
    return False


def _a_replacement_failed(turn_respawn: Callable[[bool], None], directory: Path, stopped: threading.Event) -> bool:
    while not stopped.wait(_POLL_SECONDS):
        if _turn_off_on_failure(turn_respawn, directory):
            return True
    return False


def _supervise(
    turn_respawn: Callable[[bool], None],
    directory: Path,
    workers: Callable[[], int],
    a_worker_exited: Callable[[], bool],
    stopped: threading.Event,
) -> None:
    if _every_worker_started(turn_respawn, directory, workers, a_worker_exited, stopped):
        turn_respawn(True)
        print_startup_message("LiteLLM Proxy: every Granian worker started, so a worker that exits is now replaced")
        if _a_replacement_failed(turn_respawn, directory, stopped):
            print_startup_warning(
                "LiteLLM Proxy: a replacement Granian worker failed its startup, so the proxy stops\n"
            )
    while not stopped.wait(_POLL_SECONDS):
        _ = _turn_off_on_failure(turn_respawn, directory)


@contextmanager
def respawn_after_startup(
    turn_respawn: Callable[[bool], None],
    workers: Callable[[], int],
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
        args=(turn_respawn, directory, workers, a_worker_exited, stopped),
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
