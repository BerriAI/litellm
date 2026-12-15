import asyncio
from collections.abc import Mapping
from typing import Final

import pytest

from litellm.litellm_core_utils.total_deadline import (
    InvalidTotalTimeout,
    TotalTimeout,
    TotalTimeoutExpired,
    current_total_deadline,
    sync_total_deadline,
    total_deadline,
    total_timeout_from_request,
    total_timeout_held,
    within_total_timeout,
)


@pytest.mark.parametrize(
    ("header", "body", "expected"),
    [
        (None, {}, None),
        (None, {"total_timeout": 10}, TotalTimeout(10.0, from_body=True)),
        (None, {"total_timeout": "2.5"}, TotalTimeout(2.5, from_body=True)),
        ("4", {}, TotalTimeout(4.0, from_body=False)),
        ("4", {"total_timeout": 10}, TotalTimeout(4.0, from_body=False)),
        ("4", {"total_timeout": "bad"}, TotalTimeout(4.0, from_body=False)),
    ],
    ids=["absent", "body", "body_numeric_string", "header", "header_wins", "header_wins_over_a_bad_body"],
)
def test_total_timeout_is_read_from_the_header_first_then_the_body(
    header: str | None, body: Mapping[str, object], expected: TotalTimeout | None
) -> None:
    assert total_timeout_from_request(header, body) == expected


@pytest.mark.parametrize(
    "value",
    [None, True, False, 0, -1, "0", "-2", "nan", "inf", "-inf", float("nan"), 10**400, "ten", "", [10], {"s": 10}],
)
def test_a_total_timeout_that_is_not_a_positive_finite_number_of_seconds_is_invalid(value: object) -> None:
    assert isinstance(total_timeout_from_request(None, {"total_timeout": value}), InvalidTotalTimeout)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "ten", ""])
def test_an_invalid_total_timeout_header_is_invalid(value: str) -> None:
    assert isinstance(total_timeout_from_request(value, {}), InvalidTotalTimeout)


async def _yield_to_the_event_loop_inside_a_hold_that_wraps_a_finished_hold(finished: asyncio.Event) -> None:
    async with total_deadline(0, from_body=True):
        async with total_timeout_held():
            async with total_timeout_held():
                pass
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            finished.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)


async def test_a_nested_hold_keeps_the_deadline_off_until_the_outermost_hold_exits() -> None:
    finished = asyncio.Event()
    with pytest.raises(TotalTimeoutExpired):
        await _yield_to_the_event_loop_inside_a_hold_that_wraps_a_finished_hold(finished)
    assert finished.is_set(), "the outer hold was interrupted after the inner hold exited"


def test_a_sync_total_deadline_expires_once_its_clock_reaches_it_and_ends_with_its_block() -> None:
    ticks: Final = iter([0.0, 4.9, 5.0])
    with sync_total_deadline(5, clock=lambda: next(ticks)):
        deadline: Final = current_total_deadline()
        assert deadline is not None
        assert [deadline.expired(), deadline.expired()] == [False, True]
    assert current_total_deadline() is None


async def test_a_hold_inside_a_sync_total_deadline_runs_its_block() -> None:
    ran: Final = asyncio.Event()
    with sync_total_deadline(5):
        async with total_timeout_held():
            ran.set()
    assert ran.is_set()


@pytest.mark.parametrize(
    ("sent", "left", "expected"),
    [
        ({}, 5.0, 5.0),
        ({"timeout": None}, 4.2, 5.0),
        ({"timeout": 30}, 29.97, 30.0),
        ({"timeout": 30}, 0.37, 0.4),
        ({}, 0.0035, 0.1),
        ({"timeout": "3"}, 5.0, 3.0),
        ({"timeout": 0.25}, 0.37, 0.25),
    ],
    ids=[
        "unset",
        "none",
        "longer_than_the_time_left",
        "under_a_second_left",
        "a_few_milliseconds_left",
        "shorter_than_the_time_left",
        "shorter_than_the_rounded_time_left",
    ],
)
def test_a_sync_attempt_waits_on_its_provider_no_longer_than_its_total_timeout_has_left_rounded_up(
    sent: Mapping[str, object], left: float, expected: float
) -> None:
    ticks: Final = iter([0.0, 30 - left])
    with sync_total_deadline(30, clock=lambda: next(ticks)):
        assert within_total_timeout(sent) == {"timeout": expected}


def test_a_sync_attempt_outside_a_total_timeout_keeps_its_provider_timeout() -> None:
    assert within_total_timeout({"timeout": 30}) == {"timeout": 30}
