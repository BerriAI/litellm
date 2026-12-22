import os
import signal
import sys
from pathlib import Path
from typing import Final


def emit(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def request_permission() -> None:
    emit("continue")
    if sys.stdin.buffer.readline(4) != b"go\n":
        raise SystemExit(1)


def scan() -> None:
    # Startup closes stdin after the OS controls are installed, without supplying a cloud identity.
    request: Final = sys.stdin.buffer.readline(8192)
    if not request:
        return
    if not request.endswith(b"\n"):
        emit("invalid")
        return

    from agent_discovery.cloud import Reader, Retryable, Throttled
    from agent_discovery.contracts import DiscoverySource, ScopeMismatch
    from pydantic import TypeAdapter

    adapter: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
    source: Final = DiscoverySource.model_validate_json(request)
    reader: Final = Reader(source, request_permission)

    def send_page(line: bytes) -> bool:
        if not line.endswith(b"\n"):
            emit("invalid")
            return False
        page: Final = reader.read_page(adapter.validate_json(line))
        emit(page.model_dump_json())
        return page.cursor is not None

    try:
        while line := sys.stdin.buffer.readline(100 * 1024):
            if not send_page(line):
                return
    except Throttled as error:
        emit(f"throttled {error.retry_after}")
    except Retryable as error:
        emit(f"transient {error.retry_after}")
    except PermissionError:
        emit("denied")
    except ScopeMismatch:
        emit("scope")
    except (ValueError, KeyError, TypeError):
        emit("invalid")
    except TimeoutError:
        emit("timeout")
    except OSError:
        emit("transient")


if __name__ == "__main__":
    if sys.platform != "linux":
        sys.exit(1)

    import ctypes
    import resource

    libc: Final = ctypes.CDLL(None)
    if not hasattr(libc, "prctl") or libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(sys.argv[1]):
        sys.exit(1)
    # A crash dump would contain the cloud credentials, and writing it delays the exit.
    if libc.prctl(4, 0, 0, 0, 0):
        sys.exit(1)
    resource.setrlimit(resource.RLIMIT_CPU, (29, 30))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    scan()
