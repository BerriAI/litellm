import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Final

import anyio
from typing_extensions import TypeAliasType

from litellm.types.utils import GenericStreamingChunk, ModelResponseStream

_UpstreamChunk = TypeAliasType(
    "_UpstreamChunk", bytes | GenericStreamingChunk | ModelResponseStream | Mapping[str, object]
)


async def _read_or_client_detach(read_task: asyncio.Task[_UpstreamChunk], client_detached: asyncio.Event) -> bool:
    """Wait for the upstream read, returning True if the client detached before it completed.

    The drain cap used to be consulted only after the next chunk arrived, so a
    provider that stayed silent (extended thinking) kept generating after the
    client left. Racing the read lets the caller act on the disconnect at once.
    """
    detach_waiter: Final = asyncio.ensure_future(client_detached.wait())
    try:
        await asyncio.wait(frozenset((read_task, detach_waiter)), return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not detach_waiter.done():
            detach_waiter.cancel()
    return client_detached.is_set() and not read_task.done()


async def _cancel_pending_read(read_task: asyncio.Task[_UpstreamChunk] | None) -> None:
    """Cancel a read still parked on the upstream so the stream can be closed without racing it."""
    if read_task is None or read_task.done():
        return
    read_task.cancel()
    with anyio.CancelScope(shield=True):
        await asyncio.gather(read_task, return_exceptions=True)


class DetachedAwareUpstreamReader:
    """Reads an upstream stream, stopping at once when a detached client leaves no drain slot.

    The drain cap was previously checked only inside the read loop, after a
    chunk arrived, so a disconnect while the provider was silent left the read
    parked and generation running. Each read now races the disconnect. When a
    slot is free the reader keeps draining as before; when none is free it
    reports ``drain_cap_hit`` without waiting for another chunk.
    """

    def __init__(
        self,
        completion_stream: AsyncIterator[_UpstreamChunk],
        client_detached: asyncio.Event,
        claim_drain_slot: Callable[[], bool],
    ) -> None:
        self._completion_stream: Final = completion_stream
        self._client_detached: Final = client_detached
        self._claim_drain_slot: Final = claim_drain_slot
        self._read_task: asyncio.Task[_UpstreamChunk] | None = None
        self._draining_detached = False
        self._drain_cap_hit = False

    @property
    def drain_cap_hit(self) -> bool:
        return self._drain_cap_hit

    async def next_chunk(self) -> _UpstreamChunk | None:
        """The next upstream chunk, or None once the stream ended or the drain cap was hit."""
        if self._drain_cap_hit:
            return None
        if self._read_task is not None:
            return await self._take_read(self._read_task)
        if not self._draining_detached and self._client_detached.is_set():
            if not self._claim_drain_slot():
                self._drain_cap_hit = True
                return None
            self._draining_detached = True
        if self._draining_detached:
            return await self._read_while_draining()
        read_task: Final = asyncio.ensure_future(self._completion_stream.__anext__())
        self._read_task = read_task
        if await _read_or_client_detach(read_task, self._client_detached):
            if not self._claim_drain_slot():
                self._drain_cap_hit = True
                return None
            self._draining_detached = True
        return await self._take_read(read_task)

    async def _read_while_draining(self) -> _UpstreamChunk | None:
        try:
            return await self._completion_stream.__anext__()
        except StopAsyncIteration:
            return None

    async def _take_read(self, read_task: asyncio.Task[_UpstreamChunk]) -> _UpstreamChunk | None:
        try:
            return await read_task
        except StopAsyncIteration:
            return None
        finally:
            if read_task.done():
                self._read_task = None

    async def aclose(self) -> None:
        await _cancel_pending_read(self._read_task)
