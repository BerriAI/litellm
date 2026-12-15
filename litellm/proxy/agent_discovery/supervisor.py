import asyncio
import json
import os
import signal
import sys
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from .contracts import Agent, Page, Source
from .scans import Failure

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout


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


@dataclass(slots=True)
class Dispatch:
    renew: Callable[[Callable[[], None]], Awaitable[bool]] | None = None
    # Only an unsent request or a confirmed reply can release the quota on interruption.
    interrupted: Outcome | None = Outcome("internal")

    async def enqueue(self, child: Process, payload: bytes) -> bool:
        def send() -> None:
            # Stop cannot commit between ownership verification and a page request.
            if child.stdin is None or child.stdin.is_closing() or child.returncode is not None:
                raise BrokenPipeError
            try:
                child.stdin.write(payload)
            except RuntimeError as error:
                raise BrokenPipeError from error
            # The child must wait for permission even after receiving a source or cursor.
            if payload == b"go\n":
                self.interrupted = None

        if self.renew is not None:
            return await self.renew(send)
        send()
        return True

    async def read_page(self, child: Process, payload: bytes) -> tuple[Page | Outcome, int]:
        if child.stdout is None:
            raise RuntimeError("Missing child stdout")
        async with timeout(8):
            while await self.enqueue(child, payload):
                try:
                    frame = await child.stdout.readuntil()
                except asyncio.LimitOverrunError:
                    return Outcome("limit", receipt=False), 0
                except asyncio.IncompleteReadError:
                    return _unexpected_exit(await child.wait(), receipt=False), 0
                reply = self.receive(frame)
                if reply is not None:
                    return reply, len(frame)
                payload = b"go\n"  # rebind-ok: authorize one more provider call within this page
        return Outcome("internal"), 0

    def receive(self, frame: bytes) -> Page | Outcome | None:
        if frame == b"continue\n":
            self.interrupted = Outcome("internal")
            return None
        if failure := _failure(frame):
            if failure.receipt:
                self.interrupted = failure
            return failure
        page: Final = Page.model_validate_json(frame)
        self.interrupted = Outcome("internal")
        return page


async def _pages(child: Process, source: Source, request: Dispatch) -> Outcome:
    tokens: Final = set[str]()
    agents: Final = dict[str, Agent]()
    size = 0  # rebind-ok: accumulate bytes across pages
    payload = source.model_dump_json().encode() + b"\nnull\n"  # rebind-ok: later requests carry only the cursor
    for _ in range(1000):
        page, length = await request.read_page(child, payload)
        if isinstance(page, Outcome):
            return page
        size += length
        if size > 32 * 1024 * 1024 or len(agents) + len(page.agents) > 100000:
            return Outcome("limit")
        for agent in page.agents:
            if agent.external_id in agents:
                return Outcome("invalid")
            agents[agent.external_id] = agent
        if page.cursor is None:
            return Outcome(None, tuple(agents.values()))
        if source.provider == "aws_agentcore" and (len(page.cursor) > 2048 or any(c.isspace() for c in page.cursor)):
            return Outcome("invalid")
        if page.cursor in tokens:
            return Outcome("invalid")
        tokens.add(page.cursor)
        payload = json.dumps(page.cursor).encode() + b"\n"
    return Outcome("limit")


async def _memory(child: Process) -> Outcome:
    stat: Final = Path(f"/proc/{child.pid}/statm")
    while child.returncode is None:
        try:
            resident = int(stat.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except FileNotFoundError:
            break
        if resident >= 256 * 1024 * 1024:
            return Outcome("limit", receipt=False)
        await asyncio.sleep(0.25)
    await asyncio.Future()
    raise RuntimeError


async def _drain(child: Process) -> None:
    # A paused pipe can keep wait() blocked even after SIGKILL.
    if child.stdout is not None:
        while await child.stdout.read(65536):
            pass
    await child.wait()


async def _terminate(child: Process) -> None:
    if child.returncode is None:
        try:
            child.terminate()
            await asyncio.wait_for(_drain(child), 1)
        except (asyncio.TimeoutError, OSError):
            if child.returncode is None:
                with suppress(OSError):
                    child.kill()
    # Even if signaling failed, keep the reservation until the child exits.
    try:
        await _drain(child)
    finally:
        await child.wait()


async def _cleanup(
    child: Process, pages: asyncio.Task[Outcome], memory: asyncio.Task[Outcome], request: Dispatch
) -> None:
    pages.cancel()
    memory.cancel()
    await asyncio.gather(pages, memory, return_exceptions=True)
    try:
        # A dispatch commit can fail or be cancelled with a complete reply already in the pipe.
        interrupted: Final = pages.cancelled() or pages.exception() is not None
        if interrupted and request.interrupted is None and child.stdout is not None:
            with suppress(asyncio.TimeoutError, asyncio.LimitOverrunError, asyncio.IncompleteReadError, ValueError):
                async with timeout(0.1):
                    request.receive(await child.stdout.readuntil())
    finally:
        await _terminate(child)


async def _reap_after_launch(launch: asyncio.Task[Process]) -> None:
    try:
        child: Final = await launch
    except OSError:
        return
    await _terminate(child)


async def complete_cleanup(cleanup: asyncio.Task[None], *, cancelling: bool = False) -> None:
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


async def run(source: Source, environment: Mapping[str, str], dispatch: Dispatch | None = None) -> Outcome:
    launch: Final = asyncio.create_task(
        asyncio.create_subprocess_exec(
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
    )
    try:
        child: Final = await asyncio.shield(launch)
    except asyncio.CancelledError:
        await complete_cleanup(asyncio.create_task(_reap_after_launch(launch)))
        raise
    except OSError:
        # The child needs its source over stdin before it can contact a provider.
        return Outcome("internal")
    return await supervise(child, source, dispatch)


async def supervise(child: Process, source: Source, dispatch: Dispatch | None = None) -> Outcome:
    request: Final = dispatch or Dispatch()
    pages: Final = asyncio.create_task(_pages(child, source, request))
    memory: Final = asyncio.create_task(_memory(child))
    try:
        done, _ = await asyncio.wait((pages, memory), return_when=asyncio.FIRST_COMPLETED, timeout=300)
        if not done:
            return Outcome("timeout", receipt=False)
        if memory in done:
            return memory.result()
        return pages.result()
    except asyncio.TimeoutError:
        return Outcome("timeout", receipt=False)
    except (BrokenPipeError, ConnectionResetError):
        # A child can fail before the first write or between provider calls.
        if child.returncode and request.interrupted == Outcome("internal"):
            return _unexpected_exit(child.returncode, receipt=True)
        return request.interrupted or Outcome("invalid", receipt=False)
    except ValueError:
        return request.interrupted or Outcome("invalid", receipt=False)
    finally:
        # Cancellation during pipe shutdown must wait for the child to be reaped.
        await complete_cleanup(asyncio.create_task(_cleanup(child, pages, memory, request)))
