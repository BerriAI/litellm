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


def _retry_output(child: subprocess.Popen[bytes], error: subprocess.TimeoutExpired) -> bytes:
    copied: Final = error.stdout if isinstance(error.stdout, bytes) else b""
    if os.name != "posix" or child.stdout is None:
        return copied
    if child.stdout.closed:
        # A timeout waiting for exit can leave all bytes cached in communicate after EOF.
        return copied or child.communicate(timeout=0)[0]
    os.set_blocking(child.stdout.fileno(), False)
    return copied + (child.stdout.read(10) or b"")


def _retry(code: int, data: bytes) -> Retryable:
    if not data.isdigit():
        raise OSError("invalid discovery reader retry delay")
    failure: Final = Throttled if code == 4 else Retryable
    return failure(data.decode("ascii"))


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
            if isinstance(error, subprocess.TimeoutExpired) and child.returncode in (4, 5):
                raise _retry(child.returncode, _retry_output(child, error)) from None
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
        raise _retry(child.returncode, output)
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
