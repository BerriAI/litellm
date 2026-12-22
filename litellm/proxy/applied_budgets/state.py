"""Which tables budgets are read from and written to while they move onto applied budgets.

``use_applied_budgets`` is off, on, or rolled_back. Turning it on copies limits, then switches reads and
new spend over, then moves the spend left on the legacy rows. Rolling back switches reads and new spend to
the legacy rows at once, then returns the limits edited since and the spend left on applied budgets. While
spend is moving, the two sides are added together, so a cost counts wherever it lands.
"""

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

Mode: TypeAlias = Literal["off", "on", "rolled_back"]
Phase: TypeAlias = Literal["copying_limits", "moving_spend", "copying_back", "done"]
Side: TypeAlias = Literal["legacy", "applied"]


@dataclass(frozen=True, slots=True)
class MigrationState:
    mode: Mode = "off"
    phase: Phase = "done"
    cursor: str | None = None
    run: int = 0


@dataclass(frozen=True, slots=True)
class Routing:
    read_limits: Side
    write_limits: frozenset[Side]
    read_spend: frozenset[Side]
    write_spend: Side


@dataclass(frozen=True, slots=True)
class TransitionRefused:
    reason: str


_LEGACY: Final[frozenset[Side]] = frozenset(("legacy",))
_APPLIED: Final[frozenset[Side]] = frozenset(("applied",))
_BOTH: Final[frozenset[Side]] = _LEGACY | _APPLIED

LEGACY_ROUTING: Final = Routing("legacy", _LEGACY, _LEGACY, "legacy")

_ROUTING: Final = MappingProxyType(
    {
        ("off", "done"): LEGACY_ROUTING,
        ("on", "copying_limits"): Routing("legacy", _BOTH, _LEGACY, "legacy"),
        ("on", "moving_spend"): Routing("applied", _APPLIED, _BOTH, "applied"),
        ("on", "done"): Routing("applied", _APPLIED, _APPLIED, "applied"),
        ("rolled_back", "copying_back"): Routing("legacy", _LEGACY, _BOTH, "legacy"),
        ("rolled_back", "done"): LEGACY_ROUTING,
    }
)

_NEXT_PHASE: Final = MappingProxyType(
    {
        ("on", "copying_limits"): "moving_spend",
        ("on", "moving_spend"): "done",
        ("rolled_back", "copying_back"): "done",
    }
)


def routing(state: MigrationState) -> Routing:
    return _ROUTING[(state.mode, state.phase)]


def advance(state: MigrationState) -> MigrationState:
    """The state once the job has finished the current phase for every entity."""
    following: Final = _NEXT_PHASE.get((state.mode, state.phase))
    return state if following is None else replace(state, phase=following, cursor=None)


def request_mode(state: MigrationState, target: Mode) -> MigrationState | TransitionRefused:
    if target == state.mode:
        return state
    match (state.mode, target):
        case ("off", "on"):
            return _start(state, "on", "copying_limits")
        case ("on", "rolled_back"):
            return _start(state, "rolled_back", "copying_back")
        case ("rolled_back", _) if state.phase != "done":
            return TransitionRefused("The rollback is still copying budgets back. Try again once it is done.")
        case ("rolled_back", "on"):
            return _start(state, "on", "copying_limits")
        case ("rolled_back", "off"):
            return replace(state, mode="off", phase="done", cursor=None, run=state.run + 1)
        case ("on", "off"):
            return TransitionRefused("Set use_applied_budgets to rolled_back first, so edits made since are kept.")
        case _:
            return TransitionRefused("There is nothing to roll back, because applied budgets were never turned on.")


def _start(state: MigrationState, mode: Mode, phase: Phase) -> MigrationState:
    return replace(state, mode=mode, phase=phase, cursor=None, run=state.run + 1)
