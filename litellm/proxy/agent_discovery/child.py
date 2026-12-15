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
    from agent_discovery.cloud import Reader, Retryable, Throttled
    from agent_discovery.contracts import ScopeMismatch, Source
    from pydantic import TypeAdapter

    adapter: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
    source: Final = Source.model_validate_json(sys.stdin.buffer.readline(8192))
    reader: Final = Reader(source, request_permission)
    try:
        for line in sys.stdin.buffer:
            page = reader.read_page(adapter.validate_json(line))
            emit(page.model_dump_json())
            if page.cursor is None:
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
    import ctypes
    import resource

    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(sys.argv[1]):
        sys.exit(1)
    resource.setrlimit(resource.RLIMIT_CPU, (29, 30))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    scan()
