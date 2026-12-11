from dataclasses import dataclass
from typing import Final, Generic, Protocol, TypeVar

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class CapabilityFailed:
    reason: str
    timed_out: bool = False


UNRESOLVED: Final = CapabilityFailed(reason="unresolved")


class Pending(Generic[_T]):
    """Placeholder for one capability op. The round's flush resolves it once; later resolutions are ignored so
    a deadline that already failed the op is never overwritten by a late backend reply."""

    __slots__ = ("_done", "_outcome")

    def __init__(self) -> None:
        self._outcome: _T | CapabilityFailed = UNRESOLVED
        self._done: bool = False

    @property
    def outcome(self) -> _T | CapabilityFailed:
        return self._outcome

    @property
    def done(self) -> bool:
        return self._done

    def resolve(self, outcome: _T | CapabilityFailed) -> bool:
        if self._done:
            return False
        self._outcome = outcome
        self._done = True
        return True

    def fail(self, failure: CapabilityFailed) -> bool:
        return self.resolve(failure)


class Resolvable(Protocol):
    @property
    def outcome(self) -> object: ...

    @property
    def done(self) -> bool: ...

    def fail(self, failure: CapabilityFailed) -> bool: ...


def failed(failure: CapabilityFailed) -> "Pending[_T]":
    pending: Final[Pending[_T]] = Pending()
    pending.resolve(failure)
    return pending


@dataclass(frozen=True, slots=True)
class WindowInfo:
    window_s: int
    index: int


@dataclass(frozen=True, slots=True)
class Reservation:
    callback: str
    capability: str
    key: str
    amount: int
    window: WindowInfo | None = None


@dataclass(frozen=True, slots=True)
class ReserveResult:
    allowed: bool
    current: int
    limit: int
    reservation: Reservation | None
