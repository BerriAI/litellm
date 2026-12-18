"""Turn on Granian's worker respawn only once every worker has finished its startup.

Granian either replaces every worker that exits or stops the whole server on the first exit. Replacing from boot
restarts workers that fail their startup, say from a config error, for minutes on end, so each worker marks itself
ready in a directory the main process created, and the main process turns respawn on once every worker has.
"""

import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Final
from uuid import uuid4

from litellm._logging import print_startup_message, print_startup_warning

READY_DIRECTORY_ENV: Final = "LITELLM_GRANIAN_READY_DIR"
_POLL_SECONDS: Final = 0.1


def mark_worker_ready() -> None:
    directory: Final = os.environ.get(READY_DIRECTORY_ENV)
    if directory is None:
        return
    with suppress(OSError):
        Path(directory, uuid4().hex).touch()


def _respawn_once_ready(
    turn_on_respawn: Callable[[], None], directory: Path, workers: int, stopped: threading.Event
) -> None:
    while not stopped.wait(_POLL_SECONDS):
        if sum(1 for _ in directory.iterdir()) >= workers:
            shutil.rmtree(directory, ignore_errors=True)
            turn_on_respawn()
            print_startup_message(
                f"LiteLLM Proxy: all {workers} Granian workers started, so a worker that exits is now replaced"
            )
            return


@contextmanager
def respawn_after_startup(turn_on_respawn: Callable[[], None], workers: int) -> Generator[None, None, None]:
    try:
        directory: Final = Path(tempfile.mkdtemp(prefix="litellm_granian_ready_"))
    except FileNotFoundError:
        print_startup_warning("LiteLLM: no usable temp directory, so Granian stops every worker when one exits\n")
        yield
        return
    os.environ[READY_DIRECTORY_ENV] = str(directory)
    stopped: Final = threading.Event()
    watcher: Final = threading.Thread(
        target=_respawn_once_ready,
        args=(turn_on_respawn, directory, workers, stopped),
        name="granian-respawn",
        daemon=True,
    )
    watcher.start()
    try:
        yield
    finally:
        stopped.set()
        watcher.join()
        _ = os.environ.pop(READY_DIRECTORY_ENV, None)
        shutil.rmtree(directory, ignore_errors=True)
