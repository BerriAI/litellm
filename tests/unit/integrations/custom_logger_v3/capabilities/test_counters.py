from typing import Final

import pytest

from litellm.integrations.custom_logger_v3.capabilities import (
    CapabilityFailed,
    CapabilityHost,
    Counters,
    ReserveResult,
)
from tests.unit.integrations.custom_logger_v3.capabilities.conftest import FakeClock, bind, memory_backends

LIMITS: Final = {"limits": Counters()}
OTHER: Final = {"other": Counters()}


async def _count(host: CapabilityHost, callback: str, key: str) -> int | None | CapabilityFailed:
    round_: Final = host.round()
    read: Final = bind(round_, callback, LIMITS).limits.get_many([key])
    await round_.flush()
    outcome: Final = read.outcome
    return outcome if isinstance(outcome, CapabilityFailed) else outcome[0]


async def test_incr_accumulates_and_get_many_reports_missing_keys_as_none(host: CapabilityHost) -> None:
    first_round: Final = host.round()
    caps: Final = bind(first_round, "budgets", LIMITS)
    first: Final = caps.limits.incr("team", 3)
    second: Final = caps.limits.incr("team", 4)
    await first_round.flush()

    read_round: Final = host.round()
    read: Final = bind(read_round, "budgets", LIMITS).limits.get_many(["team", "missing"])
    await read_round.flush()

    assert (first.outcome, second.outcome, read.outcome) == (3, 7, (7, None))


async def test_reserve_grants_up_to_the_limit_and_a_denial_leaves_the_counter_unchanged(host: CapabilityHost) -> None:
    round_: Final = host.round()
    caps: Final = bind(round_, "budgets", LIMITS)
    granted: Final = caps.limits.reserve("team", 6, limit=10)
    denied: Final = caps.limits.reserve("team", 5, limit=10)
    await round_.flush()

    granted_result: Final = granted.outcome
    assert isinstance(granted_result, ReserveResult)
    assert (granted_result.allowed, granted_result.current) == (True, 6)
    assert granted_result.reservation is not None
    assert granted_result.reservation.amount == 6
    assert denied.outcome == ReserveResult(allowed=False, current=6, limit=10, reservation=None)
    assert round_.reservations("budgets") == (granted_result.reservation,)
    assert await _count(host, "budgets", "team") == 6


async def test_settle_moves_the_counter_by_actual_minus_reserved(host: CapabilityHost) -> None:
    round_: Final = host.round()
    reserved: Final = bind(round_, "budgets", LIMITS).limits.reserve("team", 5, limit=100)
    await round_.flush()
    result: Final = reserved.outcome
    assert isinstance(result, ReserveResult)
    assert result.reservation is not None

    settle_round: Final = host.round()
    settled: Final = bind(settle_round, "budgets", LIMITS).limits.settle(result.reservation, actual=3)
    await settle_round.flush()

    assert settled.outcome == 3
    assert await _count(host, "budgets", "team") == 3


async def test_settle_refuses_a_reservation_from_another_capability(host: CapabilityHost) -> None:
    round_: Final = host.round()
    reserved: Final = bind(round_, "budgets", LIMITS).limits.reserve("team", 5, limit=100)
    await round_.flush()
    result: Final = reserved.outcome
    assert isinstance(result, ReserveResult)
    assert result.reservation is not None

    settle_round: Final = host.round()
    settled: Final = bind(settle_round, "budgets", OTHER).other.settle(result.reservation, actual=0)
    await settle_round.flush()

    assert isinstance(settled.outcome, CapabilityFailed)
    assert await _count(host, "budgets", "team") == 5


async def test_release_undoes_every_reservation_of_the_round(host: CapabilityHost, clock: FakeClock) -> None:
    round_: Final = host.round()
    caps: Final = bind(round_, "budgets", LIMITS)
    caps.limits.reserve("team", 4, limit=10)
    caps.limits.check_and_reserve("user", 2, limit=10, window_s=60)
    await round_.flush()

    released: Final = await host.release(round_.reservations("budgets"))

    assert released == (0, 0)
    assert await _count(host, "budgets", "team") == 0
    check_round: Final = host.round()
    after_release: Final = bind(check_round, "budgets", LIMITS).limits.check_and_reserve(
        "user", 10, limit=10, window_s=60
    )
    await check_round.flush()
    assert isinstance(after_release.outcome, ReserveResult)
    assert after_release.outcome.allowed


async def _window_reserve(host: CapabilityHost, amount: int) -> ReserveResult | CapabilityFailed:
    round_: Final = host.round()
    pending: Final = bind(round_, "rpm", LIMITS).limits.check_and_reserve("user", amount, limit=10, window_s=60)
    await round_.flush()
    return pending.outcome


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        pytest.param(
            ((10.0, 6), (70.0, 5), (70.0, 1)),
            ((True, 6), (True, 10), (False, 10)),
            id="previous_window_weighted_by_remaining_overlap",
        ),
        pytest.param(
            ((10.0, 6), (115.0, 9)),
            ((True, 6), (True, 10)),
            id="previous_window_almost_slid_out",
        ),
        pytest.param(
            ((10.0, 6), (190.0, 10)),
            ((True, 6), (True, 10)),
            id="two_windows_later_nothing_counts",
        ),
    ],
)
async def test_check_and_reserve_uses_a_sliding_window_across_fixed_windows(
    host: CapabilityHost,
    clock: FakeClock,
    steps: tuple[tuple[float, int], ...],
    expected: tuple[tuple[bool, int], ...],
) -> None:
    window_start: Final = clock.now - clock.now % 60

    async def step(offset: float, amount: int) -> tuple[bool, int]:
        clock.move_to(window_start + offset)
        outcome: Final = await _window_reserve(host, amount)
        assert isinstance(outcome, ReserveResult)
        return (outcome.allowed, outcome.current)

    observed: Final = tuple([await step(offset, amount) for offset, amount in steps])
    assert observed == expected


async def test_incr_ttl_expires_the_counter(clock: FakeClock) -> None:
    host: Final = CapabilityHost(memory_backends(clock), clock=clock)
    round_: Final = host.round()
    bind(round_, "budgets", LIMITS).limits.incr("team", 2, ttl_s=30)
    await round_.flush()

    clock.advance(29)
    assert await _count(host, "budgets", "team") == 2
    clock.advance(1)
    assert await _count(host, "budgets", "team") is None
