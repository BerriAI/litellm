from dataclasses import dataclass
from typing import Final

from litellm.integrations.custom_logger_v3.capabilities.batching import QueuedOp
from litellm.integrations.custom_logger_v3.capabilities.ops import BackendOp, BatchTarget
from litellm.integrations.custom_logger_v3.capabilities.results import (
    CapabilityFailed,
    Reservation,
    ReserveResult,
    Resolvable,
)
from litellm.integrations.custom_logger_v3.contract import CapabilityKind, FailPolicy


def _escape(segment: str) -> str:
    return segment.replace("%", "%25").replace(":", "%3A")


@dataclass(frozen=True, slots=True)
class CapabilityRef:
    """One declared capability of one callback. Its keys are prefixed ``<prefix>:<kind>:<namespace>:<key>`` with
    the namespace escaped, so a callback can only reach keys under its own (or its declared shared) namespace."""

    callback: str
    name: str
    kind: CapabilityKind
    namespace: str
    fail_policy: FailPolicy
    deadline_ms: int
    key_prefix: str

    def key(self, key: str) -> str:
        return f"{self.key_prefix}:{self.kind.value}:{_escape(self.namespace)}:{key}"

    def window_key(self, key: str, window_s: int, index: int) -> str:
        return f"{self.key_prefix}:{self.kind.value}.w{window_s}.{index}:{_escape(self.namespace)}:{key}"


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    ref: CapabilityRef
    pending: Resolvable


class OpQueue:
    """Every op a round handed out, in queue order, and how many of them earlier flushes already sent."""

    __slots__ = ("_entries", "_queued", "_sent")

    def __init__(self) -> None:
        self._entries: Final[list[LedgerEntry]] = []  # mutable-ok: append-only log of the round's ops
        self._queued: Final[list[QueuedOp]] = []  # mutable-ok: ops wait here until the next flush sends them
        self._sent: int = 0

    def add(self, ref: CapabilityRef, target: BatchTarget, op: BackendOp) -> None:
        self._entries.append(LedgerEntry(ref, op.result))
        self._queued.append(QueuedOp(target, op, ref.deadline_ms))

    def add_resolved(self, ref: CapabilityRef, pending: Resolvable) -> None:
        self._entries.append(LedgerEntry(ref, pending))

    def take_unsent(self) -> tuple[QueuedOp, ...]:
        unsent: Final = tuple(self._queued[self._sent :])
        self._sent = len(self._queued)
        return unsent

    def failed_closed(self, callback: str) -> CapabilityFailed | None:
        outcomes: Final = tuple(
            entry.pending.outcome
            for entry in self._callback_entries(callback, FailPolicy.fail_closed)
            if entry.pending.done
        )
        return next((outcome for outcome in outcomes if isinstance(outcome, CapabilityFailed)), None)

    def reservations(self, callback: str) -> tuple[Reservation, ...]:
        results: Final = tuple(entry.pending.outcome for entry in self._callback_entries(callback, None))
        return tuple(
            result.reservation
            for result in results
            if isinstance(result, ReserveResult) and result.reservation is not None
        )

    def _callback_entries(self, callback: str, policy: FailPolicy | None) -> tuple[LedgerEntry, ...]:
        return tuple(
            entry
            for entry in self._entries
            if entry.ref.callback == callback and policy in (None, entry.ref.fail_policy)
        )
