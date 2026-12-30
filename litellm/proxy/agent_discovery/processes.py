import asyncio
import os
import sys
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Final, TypeVar

from .contracts import Failure

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout


async def launch(environment: Mapping[str, str]) -> Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(Path(__file__).with_name("child.py")),
        str(os.getpid()),
        env=environment,
        stdin=PIPE,
        stdout=PIPE,
        stderr=DEVNULL,
        limit=2 * 1024 * 1024,
        close_fds=True,
    )


async def watch_memory(child: Process) -> Failure:
    stat: Final = Path(f"/proc/{child.pid}/statm")
    while child.returncode is None:
        try:
            if int(stat.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") >= 256 * 1024 * 1024:
                return "limit"
        except (FileNotFoundError, ProcessLookupError):
            # The child exited, or this host hides its counters and nothing can enforce the limit.
            await asyncio.sleep(1)
            if child.returncode is None:
                return "internal"
        except (OSError, IndexError, ValueError):
            return "internal"
        await asyncio.sleep(0.25)
    await asyncio.Future()
    raise RuntimeError


def _reaped(child: Process) -> bool:
    """Whether the proxy's reaper has already taken this child's exit."""
    try:
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return True
    return False


async def exited(child: Process) -> None:
    while child.returncode is None:
        try:
            async with timeout(0.25):
                await child.wait()
        except asyncio.TimeoutError:
            # uvloop never reports an exit it missed.
            if _reaped(child):
                return


async def _drain(child: Process) -> None:
    # A paused pipe can keep wait() blocked even after SIGKILL.
    if child.stdout is not None:
        while await child.stdout.read(65536):
            pass
    await exited(child)


async def terminate(child: Process) -> None:
    if child.returncode is None:
        try:
            # A reaped pid can be reused. The proxy's reaper runs on this loop, so no await between check and signal.
            if not _reaped(child):
                child.terminate()
            async with timeout(1):
                await _drain(child)
        except (asyncio.TimeoutError, OSError):
            if child.returncode is None and not _reaped(child):
                with suppress(OSError):
                    child.kill()
    # Even if signaling failed, do not return before the child has exited.
    try:
        await _drain(child)
    finally:
        await exited(child)


async def reap_after_launch(launching: asyncio.Task[Process]) -> None:
    try:
        child: Final = await launching
    except OSError:
        return
    await terminate(child)


async def controls_available() -> bool:
    """Verify child startup and memory visibility before accepting any claims."""
    if sys.platform != "linux" or not sys.executable:
        return False
    launching: Final = asyncio.create_task(launch({}))
    try:
        async with timeout(2):
            child: Final = await asyncio.shield(launching)
            if not child.stdin or not os.access(f"/proc/{child.pid}/statm", os.R_OK):
                return False
            child.stdin.close()
            return await child.wait() == 0
    except (OSError, asyncio.TimeoutError):
        return False
    finally:
        await complete_cleanup(asyncio.create_task(reap_after_launch(launching)))


_T = TypeVar("_T")


async def complete_cleanup(cleanup: asyncio.Future[_T], *, cancelling: bool = False) -> None:
    cancelled: Final = asyncio.Event()
    while not cleanup.done():
        try:
            await asyncio.wait((cleanup,))
        except asyncio.CancelledError:
            cancelled.set()
    # Shutdown must win over errors that would otherwise restart the scheduler.
    if cancelling or cancelled.is_set():
        raise asyncio.CancelledError from cleanup.exception()
    cleanup.result()
