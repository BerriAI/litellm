import asyncio
import signal
import sys
from asyncio.subprocess import Process
from collections.abc import Mapping
from contextlib import suppress
from typing import Final

from pydantic import TypeAdapter, ValidationError

from .contracts import Agent, DiscoverySource, Failed, Failure, Page
from .processes import complete_cleanup, exited, launch, reap_after_launch, terminate, watch_memory

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout


_FRAME: Final = TypeAdapter[Page | Failed](Page | Failed)


# A page holds at most 100 agents, so these bound a scan at 100,000 rows and 32 MiB.
_MAX_PAGES: Final = 1000


_MAX_BYTES: Final = 32 * 1024 * 1024


async def _read(child: Process, stdout: asyncio.StreamReader) -> tuple[Page, int] | Failed:
    try:
        line: Final = await stdout.readuntil()
        frame: Final = _FRAME.validate_json(line)
    except asyncio.LimitOverrunError:
        return Failed(failure="limit")
    except asyncio.IncompleteReadError:
        await exited(child)
        return Failed(failure="limit" if child.returncode == -signal.SIGXCPU else "crash")
    except ValidationError:
        return Failed(failure="invalid")
    return frame if isinstance(frame, Failed) else (frame, len(line))


async def _collect(child: Process, source: DiscoverySource) -> tuple[Agent, ...] | Failed:
    if child.stdin is None or child.stdout is None:
        raise RuntimeError("Missing child pipes")
    # A child that has already exited is reported by its stdout.
    with suppress(OSError, RuntimeError):
        child.stdin.write(source.model_dump_json().encode() + b"\n")
    # A private index avoids copying every row per page. Only a completed tuple escapes.
    agents: Final = dict[str, Agent]()
    cursors: Final = set[str]()
    size = 0  # rebind-ok: bytes accepted so far
    for _ in range(_MAX_PAGES):
        try:
            async with timeout(8):
                read = await _read(child, child.stdout)
        except asyncio.TimeoutError:
            return Failed(failure="timeout")
        if isinstance(read, Failed):
            return read
        page, length = read
        size += length
        if size > _MAX_BYTES:
            return Failed(failure="limit")
        if any(agent.external_id in agents for agent in page.agents):
            return Failed(failure="invalid", wait=0)
        agents.update((agent.external_id, agent) for agent in page.agents)
        if (cursor := page.cursor) is None:
            return tuple(agents.values())
        if cursor in cursors:
            return Failed(failure="invalid", wait=0)
        cursors.add(cursor)
    return Failed(failure="limit")


async def _cleanup(
    child: Process, pages: asyncio.Task[tuple[Agent, ...] | Failed], memory: asyncio.Task[Failure]
) -> None:
    # The page reader must let go of stdout before the drain can read it.
    await asyncio.gather(pages, memory, return_exceptions=True)
    await terminate(child)


async def scan(source: DiscoverySource, environment: Mapping[str, str]) -> tuple[Agent, ...] | Failed:
    """List the source's agents in a child process. The child is reaped before this returns or is cancelled."""
    launching: Final = asyncio.create_task(launch(environment))
    try:
        child: Final = await asyncio.shield(launching)
    except asyncio.CancelledError:
        await complete_cleanup(asyncio.create_task(reap_after_launch(launching)))
        raise
    except OSError:
        # No child ran, so no provider was called.
        return Failed(failure="internal", wait=0)
    return await supervise(child, source)


async def supervise(child: Process, source: DiscoverySource, *, limit: float = 300) -> tuple[Agent, ...] | Failed:
    pages: Final = asyncio.create_task(_collect(child, source))
    memory: Final = asyncio.create_task(watch_memory(child))
    try:
        done, _ = await asyncio.wait((pages, memory), timeout=limit, return_when=asyncio.FIRST_COMPLETED)
        if memory in done:
            return Failed(failure=memory.result())
        return pages.result() if pages in done else Failed(failure="timeout")
    finally:
        pages.cancel()
        memory.cancel()
        # Cancellation during pipe shutdown must wait for the child to be reaped.
        await complete_cleanup(asyncio.create_task(_cleanup(child, pages, memory)))
