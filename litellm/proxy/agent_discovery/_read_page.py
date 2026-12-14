"""Reader subprocess entry point. Preserve the worker's credential file paths."""

import os
import signal
import sys
import time
from pathlib import Path
from threading import Thread


def _watch_worker(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(0.25)
    os.killpg(os.getpgrp(), signal.SIGKILL)


if __name__ == "__main__":
    if os.name == "posix":
        Thread(target=_watch_worker, args=(int(sys.argv[1]),), daemon=True).start()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent_discovery.deadline import read_input

    sys.exit(read_input())
