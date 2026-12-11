import asyncio
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Final

from litellm.integrations.custom_logger_v3.capabilities.ops import BackendOp, BatchTarget
from litellm.integrations.custom_logger_v3.capabilities.results import CapabilityFailed


@dataclass(frozen=True, slots=True)
class QueuedOp:
    target: BatchTarget
    op: BackendOp
    deadline_ms: int


def _group(queued: Sequence[QueuedOp]) -> tuple[tuple[QueuedOp, ...], ...]:
    identities: Final[tuple[Hashable, ...]] = tuple(dict.fromkeys(item.target.batch_identity for item in queued))
    return tuple(
        tuple(item for item in queued if item.target.batch_identity == identity) for identity in identities
    )


def _fail_unresolved(batch: Sequence[QueuedOp], failure: CapabilityFailed) -> None:
    for item in batch:
        item.op.result.fail(failure)


def _backend_error(task: "asyncio.Task[None]") -> CapabilityFailed | None:
    if task.cancelled():
        return CapabilityFailed(reason="backend call cancelled")
    error: Final = task.exception()
    return None if error is None else CapabilityFailed(reason=f"backend error: {type(error).__name__}: {error}")


async def _run_batch(batch: tuple[QueuedOp, ...]) -> None:
    loop: Final = asyncio.get_running_loop()
    started: Final = loop.time()
    task: Final = asyncio.ensure_future(batch[0].target.execute(tuple(item.op for item in batch)))
    try:
        for deadline_ms in sorted({item.deadline_ms for item in batch}):
            await asyncio.wait({task}, timeout=max(0.0, started + deadline_ms / 1000 - loop.time()))
            if task.done():
                break
            _fail_unresolved(
                tuple(item for item in batch if item.deadline_ms <= deadline_ms),
                CapabilityFailed(reason=f"deadline of {deadline_ms}ms exceeded", timed_out=True),
            )
    finally:
        if not task.done():
            task.cancel()
            task.add_done_callback(_backend_error)
    if task.done():
        _fail_unresolved(batch, _backend_error(task) or CapabilityFailed(reason="backend left the op unresolved"))


async def run_batches(queued: Sequence[QueuedOp]) -> None:
    """Sends each backend client's ops as one batch, all clients concurrently. Every op is resolved on return: by its
    backend, or to a timed-out failure past its deadline, or to a failure carrying the backend's error."""
    await asyncio.gather(*(_run_batch(batch) for batch in _group(queued)))
