from collections.abc import Mapping
from itertools import product
from typing import Final

import pytest

from litellm.proxy.applied_budgets.state import (
    MigrationState,
    Mode,
    Phase,
    Routing,
    Side,
    TransitionRefused,
    advance,
    request_mode,
    routing,
)

OFF: Final = MigrationState()
COPYING: Final = MigrationState(mode="on", phase="copying_limits", cursor="user-9", run=1)
MOVING: Final = MigrationState(mode="on", phase="moving_spend", run=1)
ON: Final = MigrationState(mode="on", phase="done", run=1)
RETURNING: Final = MigrationState(mode="rolled_back", phase="copying_back", run=2)
ROLLED_BACK: Final = MigrationState(mode="rolled_back", phase="done", run=2)
REACHABLE: Final = (OFF, COPYING, MOVING, ON, RETURNING, ROLLED_BACK)


@pytest.mark.parametrize(
    ("state", "target", "mode", "phase"),
    [
        (OFF, "on", "on", "copying_limits"),
        (COPYING, "rolled_back", "rolled_back", "copying_back"),
        (MOVING, "rolled_back", "rolled_back", "copying_back"),
        (ON, "rolled_back", "rolled_back", "copying_back"),
        (ROLLED_BACK, "on", "on", "copying_limits"),
        (ROLLED_BACK, "off", "off", "done"),
    ],
)
def test_an_allowed_switch_starts_a_new_run_from_the_beginning(
    state: MigrationState, target: Mode, mode: Mode, phase: Phase
) -> None:
    assert request_mode(state, target) == MigrationState(mode=mode, phase=phase, cursor=None, run=state.run + 1)


@pytest.mark.parametrize(
    ("state", "target"),
    [
        (OFF, "rolled_back"),
        (COPYING, "off"),
        (MOVING, "off"),
        (ON, "off"),
        (RETURNING, "on"),
        (RETURNING, "off"),
    ],
)
def test_a_switch_that_would_strand_edits_or_spend_is_refused(state: MigrationState, target: Mode) -> None:
    assert isinstance(request_mode(state, target), TransitionRefused)


@pytest.mark.parametrize("state", REACHABLE)
def test_asking_for_the_current_mode_does_not_restart_the_job(state: MigrationState) -> None:
    assert request_mode(state, state.mode) == state


def test_the_job_walks_each_mode_to_done_and_then_stays_there() -> None:
    assert advance(COPYING) == MOVING
    assert advance(MOVING) == ON
    assert advance(RETURNING) == ROLLED_BACK
    assert [advance(state) for state in (OFF, ON, ROLLED_BACK)] == [OFF, ON, ROLLED_BACK]


@pytest.mark.parametrize("state", [OFF, ROLLED_BACK])
def test_off_and_a_finished_rollback_never_touch_applied_budgets(state: MigrationState) -> None:
    legacy: Final[frozenset[Side]] = frozenset(("legacy",))
    assert routing(state) == Routing("legacy", legacy, legacy, "legacy")


def test_once_on_is_done_the_legacy_rows_are_neither_read_nor_written() -> None:
    applied: Final[frozenset[Side]] = frozenset(("applied",))
    assert routing(ON) == Routing("applied", applied, applied, "applied")


def _spend_after(state: MigrationState, balances: Mapping[Side, float]) -> float:
    return sum(balances[side] for side in routing(state).read_spend)


@pytest.mark.parametrize(("before", "after"), [(COPYING, MOVING), (MOVING, RETURNING), (ON, RETURNING)])
def test_switching_phase_never_changes_the_spend_a_budget_is_checked_against(
    before: MigrationState, after: MigrationState
) -> None:
    balances: Final[Mapping[Side, float]] = {
        side: 30.0 if side in routing(before).read_spend else 0.0 for side in ("legacy", "applied")
    }
    assert _spend_after(before, balances) == _spend_after(after, balances)


@pytest.mark.parametrize("state", REACHABLE)
def test_new_spend_always_lands_somewhere_it_is_counted(state: MigrationState) -> None:
    assert routing(state).write_spend in routing(state).read_spend


@pytest.mark.parametrize("state", REACHABLE)
def test_a_limit_edit_always_reaches_the_side_limits_are_read_from(state: MigrationState) -> None:
    assert routing(state).read_limits in routing(state).write_limits


@pytest.mark.parametrize(("writer", "reader"), tuple(product((MOVING, RETURNING), repeat=2)))
def test_pods_that_disagree_while_spend_moves_still_count_each_others_costs(
    writer: MigrationState, reader: MigrationState
) -> None:
    assert routing(writer).write_spend in routing(reader).read_spend
