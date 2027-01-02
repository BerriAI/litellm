from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final

from pydantic import BaseModel, ConfigDict


class _HeldCounter(BaseModel):
    model_config = ConfigDict(frozen=True)

    counter_key: str | None = None
    reserved_cost: float | None = None
    applied_adjustment: float | None = None


class _Hold(BaseModel):
    model_config = ConfigDict(frozen=True)

    reserved_cost: float = 0.0
    entries: tuple[_HeldCounter, ...] = ()
    finalized: bool = False

    def on(self, counter_key: str) -> float:
        if self.finalized:
            return 0.0
        return sum(
            self.reserved_cost if entry.reserved_cost is None else entry.reserved_cost
            for entry in self.entries
            if entry.counter_key == counter_key and not entry.applied_adjustment
        )


_own_reservation: Final[ContextVar[Mapping[str, object] | None]] = ContextVar("own_budget_reservation", default=None)


@contextmanager
def own_hold_excluded(budget_reservation: Mapping[str, object] | None) -> Generator[None]:
    """Budget checks in this scope judge a request without the hold its own admission still has on each counter"""
    token: Final = _own_reservation.set(budget_reservation)
    try:
        yield
    finally:
        _own_reservation.reset(token)


def own_hold_on(counter_key: str) -> float:
    reservation: Final = _own_reservation.get()
    return 0.0 if reservation is None else _Hold.model_validate(reservation).on(counter_key)
