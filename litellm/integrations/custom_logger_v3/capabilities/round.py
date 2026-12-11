import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

from litellm.integrations.custom_logger_v3.capabilities.batching import QueuedOp, run_batches
from litellm.integrations.custom_logger_v3.capabilities.handles import (
    CapabilityHandle,
    CountersHandle,
    HttpHandle,
    KvHandle,
    LookupHandle,
    SecretsHandle,
    SinkHandle,
)
from litellm.integrations.custom_logger_v3.capabilities.ledger import CapabilityRef, OpQueue
from litellm.integrations.custom_logger_v3.capabilities.ops import CapabilityBackends, Clock, CounterAdjust
from litellm.integrations.custom_logger_v3.capabilities.results import CapabilityFailed, Pending, Reservation
from litellm.integrations.custom_logger_v3.contract import CapabilityKind
from litellm.integrations.custom_logger_v3.manifest import CapabilityDecl

DEFAULT_KEY_PREFIX: Final = "litellm:cb3"
DEFAULT_RELEASE_DEADLINE_MS: Final = 250


class BoundCapabilities:
    """A callback's capability handles for one round, one attribute per declared capability name."""

    __slots__ = ("_handles",)

    def __init__(self, handles: Mapping[str, CapabilityHandle]) -> None:
        self._handles: Final = MappingProxyType(dict(handles))

    def __getattr__(self, name: str) -> CapabilityHandle:
        handle: Final = self._handles.get(name)
        if handle is None:
            raise AttributeError(f"capability {name!r} was not declared")
        return handle


class CapabilityRound:
    """One round of one stage: handlers queue ops through their bound handles, then one ``flush`` sends them all,
    one batch per backend client."""

    __slots__ = ("_backends", "_clock", "_key_prefix", "_queue")

    def __init__(self, backends: CapabilityBackends, key_prefix: str, clock: Clock) -> None:
        self._backends: Final = backends
        self._key_prefix: Final = key_prefix
        self._clock: Final = clock
        self._queue: Final = OpQueue()

    def bind(self, callback: str, decls: Mapping[str, CapabilityDecl]) -> BoundCapabilities:
        return BoundCapabilities({name: self._handle(callback, name, decl) for name, decl in decls.items()})

    def _handle(self, callback: str, name: str, decl: CapabilityDecl) -> CapabilityHandle:
        ref: Final = CapabilityRef(
            callback=callback,
            name=name,
            kind=decl.kind,
            namespace=decl.namespace or callback,
            fail_policy=decl.fail_policy,
            deadline_ms=decl.deadline_ms,
            key_prefix=self._key_prefix,
        )
        match decl.kind:
            case CapabilityKind.counters:
                return CountersHandle(ref, self._backends.counters.target, self._queue, self._clock)
            case CapabilityKind.kv:
                return KvHandle(ref, self._backends.kv.target, self._queue)
            case CapabilityKind.lookup:
                return LookupHandle(ref, self._queue)
            case CapabilityKind.sink:
                return SinkHandle(ref, self._queue)
            case CapabilityKind.http:
                return HttpHandle(ref, self._queue)
            case CapabilityKind.secrets:
                return SecretsHandle(ref, self._queue)

    async def flush(self) -> None:
        await run_batches(self._queue.take_unsent())

    def failed_closed(self, callback: str) -> CapabilityFailed | None:
        return self._queue.failed_closed(callback)

    def reservations(self, callback: str) -> tuple[Reservation, ...]:
        return self._queue.reservations(callback)


class CapabilityHost:
    """Process-wide capability runtime, built once with injected backends."""

    __slots__ = ("_backends", "_clock", "_key_prefix", "_release_deadline_ms")

    def __init__(
        self,
        backends: CapabilityBackends,
        key_prefix: str = DEFAULT_KEY_PREFIX,
        clock: Clock = time.time,
        release_deadline_ms: int = DEFAULT_RELEASE_DEADLINE_MS,
    ) -> None:
        self._backends: Final = backends
        self._key_prefix: Final = key_prefix
        self._clock: Final = clock
        self._release_deadline_ms: Final = release_deadline_ms

    def round(self) -> CapabilityRound:
        return CapabilityRound(self._backends, self._key_prefix, self._clock)

    async def release(self, reservations: Sequence[Reservation]) -> tuple[int | CapabilityFailed, ...]:
        target: Final = self._backends.counters.target
        ops: Final = tuple(
            CounterAdjust(reservation.key, -reservation.amount, Pending[int]()) for reservation in reservations
        )
        await run_batches(tuple(QueuedOp(target, op, self._release_deadline_ms) for op in ops))
        return tuple(op.result.outcome for op in ops)
