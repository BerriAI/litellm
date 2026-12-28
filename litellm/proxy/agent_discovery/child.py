import os
import signal
import sys
from pathlib import Path
from typing import Final


def emit(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def scan() -> None:
    # Startup closes stdin after the OS controls are installed, without supplying a cloud identity.
    request: Final = sys.stdin.buffer.readline(8192)
    if not request:
        return

    from agent_discovery.cloud import Reader
    from agent_discovery.contracts import DiscoverySource, Failed, ScopeMismatch
    from agent_discovery.replies import Retryable, Throttled

    def fail(failed: Failed) -> None:
        emit(failed.model_dump_json())

    try:
        if not request.endswith(b"\n"):
            raise ValueError("oversized source")
        reader: Final = Reader(DiscoverySource.model_validate_json(request))
        cursor: str | None = None  # rebind-ok: follows the provider's pages
        while True:
            page = reader.read_page(cursor)
            emit(page.model_dump_json())
            if (cursor := page.cursor) is None:
                return
    # A wait of 0: the provider answered or was never reached. The default: its answer may be lost.
    except Throttled as error:
        fail(Failed(failure="throttled", wait=error.retry_after))
    except Retryable as error:
        fail(Failed(failure="transient", wait=error.retry_after))
    except (PermissionError, FileNotFoundError):
        fail(Failed(failure="denied", wait=0))
    except ScopeMismatch:
        fail(Failed(failure="scope", wait=0))
    except (ValueError, KeyError, TypeError):
        fail(Failed(failure="invalid", wait=0))
    except TimeoutError:
        fail(Failed(failure="timeout"))
    except OSError:
        fail(Failed(failure="transient"))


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
