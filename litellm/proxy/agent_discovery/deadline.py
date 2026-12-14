import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from threading import Lock
from typing import Final

from pydantic import TypeAdapter

from .cloud import Retryable, Throttled, read_page
from .contracts import Page, Source

PAGE_SECONDS: Final = 8


class _Reader:
    def __init__(self) -> None:
        self.lock = Lock()
        self.pending: subprocess.Popen[bytes] | None = None

    def fetch(self, source: Source, cursor: str | None) -> Page:
        with self.lock:
            if self.pending is not None and self.pending.poll() is None:
                raise OSError("previous reader has not exited")
            return self._start(source, cursor)

    def _start(self, source: Source, cursor: str | None) -> Page:
        deadline: Final = time.monotonic() + PAGE_SECONDS
        payload: Final = json.dumps([source.model_dump(), cursor]).encode()
        child: Final = subprocess.Popen(
            # Load only the provider adapter. Importing all of LiteLLM can consume
            # the page deadline before credential acquisition starts.
            [sys.executable, str(Path(__file__).with_name("_read_page.py")), str(os.getpid())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.pending = child
        return _receive(child, payload, deadline)


fetch: Final = _Reader().fetch


def _receive(child: subprocess.Popen[bytes], payload: bytes, deadline: float) -> Page:
    try:
        output, _ = child.communicate(payload, timeout=deadline - time.monotonic())
    except BaseException as error:
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(child.pid, signal.SIGKILL)
            else:
                child.kill()
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            raise TimeoutError("reader cleanup deadline exceeded") from None
        finally:
            for pipe in (child.stdout, child.stdin):
                if pipe is not None:
                    pipe.close()
        if isinstance(error, subprocess.TimeoutExpired):
            raise TimeoutError("discovery page deadline exceeded") from None
        raise
    # A completed retry response can still protect aliases when this process resumes late.
    if child.returncode in (4, 5):
        failure: Final = Throttled if child.returncode == 4 else Retryable
        raise failure(output.decode("ascii"))
    if time.monotonic() >= deadline:
        raise TimeoutError("discovery page deadline exceeded")
    if child.returncode == 2:
        raise PermissionError
    if child.returncode == 3:
        raise ValueError("invalid provider page")
    if child.returncode:
        raise OSError("discovery reader failed")
    return Page.model_validate_json(output)


def read_input() -> int:
    definition, cursor = TypeAdapter(tuple[Source, str | None]).validate_json(sys.stdin.buffer.read())
    try:
        page: Final = read_page(definition, cursor)
    except PermissionError:
        return 2
    except ValueError:
        return 3
    except Retryable as error:
        sys.stdout.write(str(error.retry_after))
        return 4 if isinstance(error, Throttled) else 5
    except OSError:
        return 1
    sys.stdout.buffer.write(page.model_dump_json().encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(read_input())
