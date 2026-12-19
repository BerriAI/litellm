import asyncio
import json
import signal
import sys
from asyncio.subprocess import Process
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Final

from pydantic import ValidationError

from .contracts import Agent, DiscoverySource, Page
from .scans import Failure

if sys.version_info >= (3, 11):
    from asyncio import timeout_at
else:
    from async_timeout import timeout_at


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
