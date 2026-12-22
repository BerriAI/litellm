import asyncio
import json
import os
import signal
import sys
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, TypeVar

from pydantic import ValidationError

from .contracts import Agent, DiscoverySource, Page
from .scans import Failure

if sys.version_info >= (3, 11):
    from asyncio import timeout, timeout_at
else:
    from async_timeout import timeout, timeout_at


@dataclass(frozen=True, slots=True)
class Outcome:
    failure: Failure | None
    agents: tuple[Agent, ...] | None = None
    wait: int = 0
    receipt: bool = True


def _unexpected_exit(code: int, *, receipt: bool) -> Outcome:
    return Outcome("limit" if code == -signal.SIGXCPU else "crash", receipt=receipt)


def _failure(frame: bytes) -> Outcome | None:
    if frame == b"throttled\n" or frame.startswith((b"throttled ", b"transient ")):
        kind, _, delay = frame.removesuffix(b"\n").partition(b" ")
        if not delay.isdigit() or len(delay) > 12:
            return Outcome("invalid", receipt=False)
        return Outcome("throttled" if kind == b"throttled" else "transient", wait=int(delay))
    if frame == b"timeout\n":
        return Outcome("timeout", receipt=False)
    if frame == b"denied\n":
        return Outcome("denied")
    if frame == b"transient\n":
        return Outcome("transient", receipt=False)
    if frame == b"scope\n":
        return Outcome("scope")
    if frame == b"invalid\n":
        return Outcome("invalid")
    return None


class Dispatch:
    def __init__(self, authorize: Callable[[Callable[[], None]], Awaitable[bool]] | None = None) -> None:
        self.authorize = authorize
        self.interrupted: Outcome | None = Outcome("internal")
        # A private index avoids copying up to 100,000 rows per page. Only a completed tuple escapes.
        self._agents: Final = dict[str, Agent]()
        self._size = 0
        self._cutoff: Failure | None = None
        self._deadline = 0.0

    def abort(self, failure: Failure) -> Outcome:
        self._cutoff = failure
        if self.interrupted is not None and self.interrupted.failure in (None, "internal"):
            self.interrupted = Outcome(failure)
        return Outcome(failure, receipt=False)

    def completed(self, outcome: Outcome) -> Outcome:
        # Reaping can be cancelled after the last frame. No permit means no outstanding provider call.
        if outcome.receipt or self.interrupted == Outcome("internal"):
            self.interrupted = replace(outcome, receipt=True)
        return outcome

    async def enqueue(self, child: Process, payload: bytes) -> bool:
        def send() -> None:
            # Stop cannot commit between ownership verification and a page request.
            if asyncio.get_running_loop().time() >= self._deadline:
                raise asyncio.TimeoutError
            if child.stdin is None or child.stdin.is_closing() or child.returncode is not None:
                raise BrokenPipeError
            try:
                child.stdin.write(payload)
            except RuntimeError as error:
                raise BrokenPipeError from error
            # The child must wait for permission even after receiving a source or cursor.
            if payload == b"go\n":
                self.interrupted = None

        if self.authorize is not None:
            return await self.authorize(send)
        send()
        return True

    async def _read_frame(self, child: Process) -> Page | Outcome | None:
        if child.stdout is None:
            raise RuntimeError("Missing child stdout")
        try:
            frame: Final = await child.stdout.readuntil()
        except asyncio.LimitOverrunError:
            return Outcome("limit", receipt=False)
        except asyncio.IncompleteReadError:
            return _unexpected_exit(await child.wait(), receipt=False)
        return self.receive(frame)

    async def read_page(self, child: Process, payload: bytes, scan_deadline: float) -> Page | Outcome:
        # The page budget includes credential refresh, all detail calls and their lease checks.
        self._deadline = min(scan_deadline, asyncio.get_running_loop().time() + 8)
        async with timeout_at(self._deadline):
            if not await self.enqueue(child, payload):
                return Outcome("internal")
            while (response := await self._read_frame(child)) is None:
                if not await self.enqueue(child, b"go\n"):
                    return Outcome("internal")
            return response

    def receive(self, frame: bytes) -> Page | Outcome | None:
        if frame == b"continue\n":
            self.interrupted = Outcome(self._cutoff or "internal")
            return None
        if failure := _failure(frame):
            if failure.receipt:
                self.interrupted = failure
            return failure
        try:
            page: Final = Page.model_validate_json(frame)
        except ValidationError:
            return Outcome("invalid", receipt=False)
        # After a deadline a late page confirms the receipt, but cannot publish inventory.
        if self._cutoff or asyncio.get_running_loop().time() >= self._deadline:
            self.interrupted = Outcome(self._cutoff or "timeout")
            return self.interrupted
        self._size += len(frame)
        if self._size > 32 * 1024 * 1024 or len(self._agents) + len(page.agents) > 100000:
            self.interrupted = Outcome("limit")
        elif any(agent.external_id in self._agents for agent in page.agents):
            self.interrupted = Outcome("invalid")
        else:
            self._agents.update((agent.external_id, agent) for agent in page.agents)
            if page.cursor is not None:
                self.interrupted = Outcome("internal")
                return page
            self.interrupted = Outcome(None, tuple(self._agents.values()))
        return self.interrupted

    async def pages(self, child: Process, source: DiscoverySource, deadline: float) -> Outcome:
        tokens = frozenset[str]()  # rebind-ok: remember previously dispatched cursors across page requests
        payload = source.model_dump_json().encode() + b"\nnull\n"  # rebind-ok: later requests carry only the cursor
        for _ in range(1000):
            if isinstance(page := await self.read_page(child, payload, deadline), Outcome):
                return page
            if not (cursor := page.cursor) or cursor in tokens:
                return Outcome("invalid")
            if source.provider == "aws_agentcore" and (len(cursor) > 2048 or any(c.isspace() for c in cursor)):
                return Outcome("invalid")
            tokens = tokens | {cursor}
            payload = json.dumps(cursor).encode() + b"\n"
        return Outcome("limit")


async def _launch(environment: Mapping[str, str]) -> Process:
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


async def _memory(child: Process) -> Failure:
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


async def _exited(child: Process) -> None:
    while child.returncode is None:
        try:
            async with timeout(0.25):
                await child.wait()
        except asyncio.TimeoutError:
            try:
                os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                # The proxy's reaper collected this exit first, and uvloop never reports an exit it missed.
                return


async def _drain(child: Process) -> None:
    # A paused pipe can keep wait() blocked even after SIGKILL.
    if child.stdout is not None:
        while await child.stdout.read(65536):
            pass
    await _exited(child)


async def _terminate(child: Process) -> None:
    if child.returncode is None:
        try:
            child.terminate()
            async with timeout(1):
                await _drain(child)
        except (asyncio.TimeoutError, OSError):
            if child.returncode is None:
                with suppress(OSError):
                    child.kill()
    # Even if signaling failed, keep the reservation until the child exits.
    try:
        await _drain(child)
    finally:
        await _exited(child)


async def _cleanup(
    child: Process, pages: asyncio.Task[Outcome], memory: asyncio.Task[Failure], request: Dispatch
) -> None:
    await asyncio.gather(pages, memory, return_exceptions=True)
    try:
        # The child can reply while the dispatch lock is being released.
        interrupted: Final = pages.cancelled() or pages.exception() is not None
        if interrupted and request.interrupted is None and child.stdout is not None:
            with suppress(asyncio.TimeoutError, asyncio.LimitOverrunError, asyncio.IncompleteReadError):
                async with timeout(1):
                    request.receive(await child.stdout.readuntil())
    finally:
        await _terminate(child)


async def _reap_after_launch(launch: asyncio.Task[Process]) -> None:
    try:
        child: Final = await launch
    except OSError:
        return
    await _terminate(child)


async def controls_available() -> bool:
    """Verify child startup and memory visibility before accepting any claims."""
    if sys.platform != "linux" or not sys.executable:
        return False
    launch: Final = asyncio.create_task(_launch({}))
    try:
        async with timeout(2):
            child: Final = await asyncio.shield(launch)
            if not child.stdin or not os.access(f"/proc/{child.pid}/statm", os.R_OK):
                return False
            child.stdin.close()
            return await child.wait() == 0
    except (OSError, asyncio.TimeoutError):
        return False
    finally:
        await complete_cleanup(asyncio.create_task(_reap_after_launch(launch)))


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


async def run(source: DiscoverySource, environment: Mapping[str, str], dispatch: Dispatch | None = None) -> Outcome:
    launch: Final = asyncio.create_task(_launch(environment))
    try:
        child: Final = await asyncio.shield(launch)
    except asyncio.CancelledError:
        await complete_cleanup(asyncio.create_task(_reap_after_launch(launch)))
        raise
    except OSError:
        # The child needs its source over stdin before it can contact a provider.
        return Outcome("internal")
    return await supervise(child, source, dispatch)


async def supervise(child: Process, source: DiscoverySource, dispatch: Dispatch | None = None) -> Outcome:
    request: Final = dispatch or Dispatch()
    deadline: Final = asyncio.get_running_loop().time() + 300
    pages: Final = asyncio.create_task(request.pages(child, source, deadline))
    memory: Final = asyncio.create_task(_memory(child))
    try:
        async with timeout_at(deadline):
            done, _ = await asyncio.wait((pages, memory), return_when=asyncio.FIRST_COMPLETED)
        if memory in done:
            return request.abort(memory.result())
        return request.completed(pages.result())
    except asyncio.TimeoutError:
        return request.abort("timeout")
    except (BrokenPipeError, ConnectionResetError):
        # A child can fail before the first write or between provider calls.
        with suppress(asyncio.TimeoutError):
            async with timeout(1):
                code: Final = await child.wait()
            if code and request.interrupted == Outcome("internal"):
                return request.completed(_unexpected_exit(code, receipt=True))
        return request.interrupted or Outcome("invalid", receipt=False)
    finally:
        # Cancel before yielding, or a lease check that just finished could still permit a provider call.
        pages.cancel()
        memory.cancel()
        # Cancellation during pipe shutdown must wait for the child to be reaped.
        await complete_cleanup(asyncio.create_task(_cleanup(child, pages, memory, request)))
