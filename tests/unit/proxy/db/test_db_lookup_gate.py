import asyncio
import gc
import time
import warnings
from collections.abc import Awaitable, Callable
from typing import Final

import pytest

from litellm.proxy.db.db_lookup_gate import (
    DBLookupDeadlineExceeded,
    DBLookupRefusedDuringStall,
    DBLookupStallTracker,
    bounded_db_lookup,
)


async def _never_answers() -> None:
    await asyncio.Event().wait()


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.asyncio
async def test_bounded_db_lookup_fails_a_stalled_lookup_at_the_deadline_and_records_the_hit():
    tracker: Final = DBLookupStallTracker()
    started: Final = time.monotonic()

    with pytest.raises(DBLookupDeadlineExceeded) as exc_info:
        await bounded_db_lookup(_never_answers(), name="team", deadline_seconds=0.05, tracker=tracker)

    assert time.monotonic() - started < 2
    assert exc_info.value.lookup == "team"
    assert exc_info.value.deadline_seconds == 0.05
    assert str(exc_info.value) == "team lookup did not answer within 0.05s"
    assert isinstance(exc_info.value, asyncio.TimeoutError)
    assert tracker.stalled_within(30) is True


@pytest.mark.asyncio
async def test_bounded_db_lookup_returns_a_prompt_answer_without_recording_a_stall():
    tracker: Final = DBLookupStallTracker()

    async def answers() -> str:
        return "row"

    assert await bounded_db_lookup(answers(), name="key", deadline_seconds=0.05, tracker=tracker) == "row"
    assert tracker.stalled_within(30) is False


class _PendingLookups:
    def __init__(self) -> None:
        self.pending = 0
        self.peak = 0

    async def never_answers(self) -> None:
        self.pending += 1
        self.peak = max(self.peak, self.pending)
        try:
            await asyncio.Event().wait()
        finally:
            self.pending -= 1


@pytest.mark.asyncio
async def test_bounded_db_lookup_fails_a_whole_stalled_burst_within_one_deadline():
    tracker: Final = DBLookupStallTracker()
    burst: Final = 200
    lookups: Final = _PendingLookups()

    results: Final = await asyncio.gather(
        *(
            bounded_db_lookup(lookups.never_answers(), name=f"key-{i}", deadline_seconds=0.1, tracker=tracker)
            for i in range(burst)
        ),
        return_exceptions=True,
    )

    assert lookups.peak == burst, (
        f"only {lookups.peak} of {burst} stalled lookups were waiting on their deadline together"
    )
    assert len(results) == burst
    assert all(isinstance(result, DBLookupDeadlineExceeded) for result in results)
    assert tracker.stalled_within(30) is True


@pytest.mark.asyncio
async def test_bounded_db_lookup_fails_at_the_deadline_even_when_the_lookup_absorbs_the_cancel():
    tracker: Final = DBLookupStallTracker()
    absorbed: Final = asyncio.Event()
    let_go: Final = asyncio.Event()

    async def absorbs_the_cancel() -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            absorbed.set()
            await let_go.wait()
        return "late row"

    started: Final = time.monotonic()
    with pytest.raises(DBLookupDeadlineExceeded):
        await asyncio.wait_for(
            bounded_db_lookup(absorbs_the_cancel(), name="key", deadline_seconds=0.05, tracker=tracker),
            timeout=2,
        )

    assert time.monotonic() - started < 1
    assert tracker.stalled_within(30) is True
    await asyncio.wait_for(absorbed.wait(), timeout=1)
    let_go.set()
    await asyncio.sleep(0)


def test_stall_tracker_reports_a_stall_only_inside_the_window():
    clock: Final = _FakeClock()
    tracker: Final = DBLookupStallTracker(clock=clock)

    assert tracker.stalled_within(30) is False
    tracker.record_hit()
    assert tracker.stalled_within(30) is True
    assert tracker.stalled_within(0) is False
    clock.now += 29.9
    assert tracker.stalled_within(30) is True
    clock.now += 0.2
    assert tracker.stalled_within(30) is False
    tracker.record_hit()
    tracker.clear()
    assert tracker.stalled_within(30) is False


class _HeldLookup:
    def __init__(self) -> None:
        self.started: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def answers_once_released(self) -> str:
        self.started.set()
        await self.release.wait()
        return "held row"

    async def fails_once_released(self) -> None:
        self.started.set()
        await self.release.wait()
        raise RuntimeError("the query failed")


async def _stalled_tracker(
    clock: Callable[[], float] = time.monotonic, window_seconds: float = 30
) -> DBLookupStallTracker:
    tracker: Final = DBLookupStallTracker(clock=clock, window_seconds=window_seconds)
    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="stalled", deadline_seconds=0.05, tracker=tracker)
    return tracker


async def _in_flight(lookup: _HeldLookup, tracker: DBLookupStallTracker) -> asyncio.Task[str]:
    call: Final = asyncio.create_task(
        bounded_db_lookup(lookup.answers_once_released(), name="in-flight", deadline_seconds=5, tracker=tracker)
    )
    await asyncio.wait_for(lookup.started.wait(), timeout=5)
    return call


async def _peak_of_five_concurrent_lookups(tracker: DBLookupStallTracker) -> int:
    lookups: Final = _PendingLookups()
    await asyncio.gather(
        *(
            bounded_db_lookup(lookups.never_answers(), name=f"key-{i}", deadline_seconds=0.05, tracker=tracker)
            for i in range(5)
        ),
        return_exceptions=True,
    )
    return lookups.peak


@pytest.mark.asyncio
async def test_bounded_db_lookup_answers_concurrent_lookups_together_while_no_lookup_has_stalled():
    tracker: Final = DBLookupStallTracker()
    all_waiting_together: Final = asyncio.Barrier(5)

    async def answers_once_all_wait(row: str) -> str:
        await all_waiting_together.wait()
        return row

    rows: Final = await asyncio.gather(
        *(
            bounded_db_lookup(answers_once_all_wait(f"row-{i}"), name=f"key-{i}", deadline_seconds=5, tracker=tracker)
            for i in range(5)
        ),
        return_exceptions=True,
    )

    assert rows == [f"row-{i}" for i in range(5)], "with no stall, every concurrent lookup must reach the database"


@pytest.mark.asyncio
async def test_bounded_db_lookup_refuses_a_lookup_unstarted_while_another_lookup_retries_a_stalled_database():
    tracker: Final = await _stalled_tracker()
    retry: Final = _HeldLookup()
    retrying: Final = await _in_flight(retry, tracker)
    refused: Final = _HeldLookup()

    with pytest.raises(DBLookupRefusedDuringStall):
        await bounded_db_lookup(refused.answers_once_released(), name="key", deadline_seconds=0.05, tracker=tracker)

    assert not refused.started.is_set(), "the refused lookup still reached the stalled database"
    assert not retrying.done(), "the refusal waited for the retrying lookup instead of coming at once"
    retry.release.set()
    assert await retrying == "held row"


@pytest.mark.asyncio
async def test_bounded_db_lookup_closes_a_refused_lookup_so_python_does_not_warn_it_was_never_awaited():
    tracker: Final = await _stalled_tracker()
    retry: Final = _HeldLookup()
    retrying: Final = await _in_flight(retry, tracker)

    async def refused_lookup() -> None:
        return None

    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        with pytest.raises(DBLookupRefusedDuringStall):
            await bounded_db_lookup(refused_lookup(), name="key", deadline_seconds=0.05, tracker=tracker)
        gc.collect()

    assert [str(warning.message) for warning in warned if "refused_lookup" in str(warning.message)] == []
    retry.release.set()
    await retrying


@pytest.mark.parametrize("row", ["row", None])
@pytest.mark.asyncio
async def test_bounded_db_lookup_lets_lookups_run_together_again_once_one_gets_an_answer(row: str | None):
    tracker: Final = await _stalled_tracker()

    async def answers() -> str | None:
        return row

    assert await bounded_db_lookup(answers(), name="team", deadline_seconds=5, tracker=tracker) is row

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)
    assert peak == 5, f"{peak} of 5 lookups reached the database together after the database answered {row!r}"


@pytest.mark.asyncio
async def test_bounded_db_lookup_keeps_reporting_the_stall_window_after_a_lookup_gets_an_answer():
    tracker: Final = await _stalled_tracker()

    async def answers() -> str:
        return "row"

    await bounded_db_lookup(answers(), name="team", deadline_seconds=5, tracker=tracker)

    assert tracker.stalled_within(30) is True, "an answer moved the time of the last stalled lookup"


@pytest.mark.asyncio
async def test_bounded_db_lookup_frees_the_turn_and_stays_stalled_when_the_retrying_lookup_passes_its_deadline():
    tracker: Final = await _stalled_tracker()

    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="team", deadline_seconds=0.05, tracker=tracker)

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)
    assert peak == 1, f"{peak} of 5 lookups reached the stalled database together, exactly 1 must retry it"


@pytest.mark.asyncio
async def test_bounded_db_lookup_frees_the_turn_and_stays_stalled_when_the_retrying_lookup_raises_another_error():
    tracker: Final = await _stalled_tracker()

    async def fails() -> None:
        raise RuntimeError("the query failed")

    with pytest.raises(RuntimeError, match="the query failed"):
        await bounded_db_lookup(fails(), name="team", deadline_seconds=5, tracker=tracker)

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)
    assert peak == 1, f"{peak} of 5 lookups reached the stalled database together, exactly 1 must retry it"


@pytest.mark.asyncio
async def test_bounded_db_lookup_frees_the_turn_and_stays_stalled_when_the_caller_of_the_retrying_lookup_is_cancelled():
    tracker: Final = await _stalled_tracker()
    retrying: Final = await _in_flight(_HeldLookup(), tracker)

    retrying.cancel()
    with pytest.raises(asyncio.CancelledError):
        await retrying

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)
    assert peak == 1, f"{peak} of 5 lookups reached the stalled database together, exactly 1 must retry it"


@pytest.mark.asyncio
async def test_bounded_db_lookup_does_not_end_a_lookup_that_was_in_flight_when_another_lookup_stalled():
    tracker: Final = DBLookupStallTracker()
    older: Final = _HeldLookup()
    in_flight: Final = await _in_flight(older, tracker)

    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="key", deadline_seconds=0.05, tracker=tracker)

    assert not in_flight.done(), "the stall of another lookup ended a lookup that was already in flight"
    older.release.set()
    assert await in_flight == "held row"


@pytest.mark.asyncio
async def test_bounded_db_lookup_keeps_the_turn_with_the_retrying_lookup_when_an_older_lookup_ends():
    tracker: Final = DBLookupStallTracker()
    older: Final = await _in_flight(_HeldLookup(), tracker)
    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="stalled", deadline_seconds=0.05, tracker=tracker)
    retry: Final = _HeldLookup()
    retrying: Final = await _in_flight(retry, tracker)

    older.cancel()
    with pytest.raises(asyncio.CancelledError):
        await older

    with pytest.raises(DBLookupRefusedDuringStall):
        await bounded_db_lookup(_never_answers(), name="key", deadline_seconds=0.05, tracker=tracker)
    retry.release.set()
    assert await retrying == "held row"


@pytest.mark.asyncio
async def test_bounded_db_lookup_stops_refusing_once_an_older_lookup_gets_an_answer_while_another_still_retries():
    tracker: Final = DBLookupStallTracker()
    older: Final = _HeldLookup()
    answering: Final = await _in_flight(older, tracker)
    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="stalled", deadline_seconds=0.05, tracker=tracker)
    retry: Final = _HeldLookup()
    retrying: Final = await _in_flight(retry, tracker)
    older.release.set()
    await answering

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 5, f"{peak} of 5 lookups reached the database together after an older lookup got an answer"
    retry.release.set()
    await retrying


@pytest.mark.asyncio
async def test_bounded_db_lookup_records_no_stall_hit_for_a_refused_lookup():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock)
    retry: Final = _HeldLookup()
    retrying: Final = await _in_flight(retry, tracker)
    clock.now += 31

    with pytest.raises(DBLookupRefusedDuringStall):
        await bounded_db_lookup(_never_answers(), name="key", deadline_seconds=0.05, tracker=tracker)

    assert tracker.stalled_within(30) is False, "the refused lookup counted as a new stalled lookup"
    retry.release.set()
    await retrying


@pytest.mark.asyncio
async def test_bounded_db_lookup_refusal_is_a_deadline_error_that_says_the_lookup_was_not_started():
    tracker: Final = await _stalled_tracker()

    _, refusal = await asyncio.gather(
        bounded_db_lookup(_never_answers(), name="team", deadline_seconds=0.05, tracker=tracker),
        bounded_db_lookup(_never_answers(), name="key", deadline_seconds=0.2, tracker=tracker),
        return_exceptions=True,
    )

    assert isinstance(refusal, DBLookupDeadlineExceeded) and isinstance(refusal, asyncio.TimeoutError)
    assert (refusal.lookup, refusal.deadline_seconds) == ("key", 0.2)
    assert str(refusal) == (
        "key lookup was not started: an earlier lookup did not answer, and 1 lookup at a time tries the database again"
    )


@pytest.mark.asyncio
async def test_stall_tracker_clear_ends_the_stall_and_frees_the_turn():
    tracker: Final = await _stalled_tracker()
    retry: Final = _HeldLookup()
    retrying: Final = await _in_flight(retry, tracker)

    tracker.clear()

    assert await _peak_of_five_concurrent_lookups(tracker) == 5, "clear() left the stall in place"
    assert await _peak_of_five_concurrent_lookups(tracker) == 1, "clear() left the turn with the lookup that held it"
    retry.release.set()
    await retrying


@pytest.mark.asyncio
async def test_bounded_db_lookup_lets_lookups_run_together_again_once_the_stall_window_passes_without_an_answer():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    clock.now += 31

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 5, f"{peak} of 5 lookups reached the database together 31s after the last stalled lookup"


@pytest.mark.asyncio
async def test_bounded_db_lookup_still_takes_turns_just_before_the_stall_window_passes():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    clock.now += 29

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 1, f"{peak} of 5 lookups reached the stalled database together 29s into a 30s stall window"


@pytest.mark.asyncio
async def test_bounded_db_lookup_keeps_refusing_beside_a_retrying_lookup_that_outlasts_the_stall_window():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    retry: Final = _HeldLookup()
    retrying: Final = await _in_flight(retry, tracker)
    clock.now += 31

    with pytest.raises(DBLookupRefusedDuringStall):
        await bounded_db_lookup(_never_answers(), name="key", deadline_seconds=0.05, tracker=tracker)

    retry.release.set()
    assert await retrying == "held row"


@pytest.mark.asyncio
async def test_bounded_db_lookup_never_refuses_a_lookup_when_the_stall_window_is_zero():
    tracker: Final = await _stalled_tracker(_FakeClock(), window_seconds=0)

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 5, f"{peak} of 5 lookups reached the database together, a stall window of 0 must turn the turns off"


@pytest.mark.asyncio
async def test_bounded_db_lookup_restarts_the_stall_window_when_the_retrying_lookup_passes_its_deadline():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    clock.now += 20
    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="retry", deadline_seconds=0.05, tracker=tracker)
    clock.now += 20

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 1, f"{peak} of 5 lookups reached the stalled database together 20s after the retry stalled too"


@pytest.mark.asyncio
async def test_bounded_db_lookup_keeps_the_time_of_the_last_stall_when_the_stall_window_ends_the_turns():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=10)
    clock.now += 15

    async def answers() -> str:
        return "row"

    await bounded_db_lookup(answers(), name="team", deadline_seconds=5, tracker=tracker)

    assert tracker.stalled_within(30) is True, "the end of the turns by time moved the time of the last stalled lookup"


async def _retry_that_raises_another_error(tracker: DBLookupStallTracker) -> None:
    async def fails() -> None:
        raise RuntimeError("the query failed")

    with pytest.raises(RuntimeError, match="the query failed"):
        await bounded_db_lookup(fails(), name="retry", deadline_seconds=5, tracker=tracker)


async def _retry_whose_caller_is_cancelled(tracker: DBLookupStallTracker) -> None:
    retrying: Final = await _in_flight(_HeldLookup(), tracker)
    retrying.cancel()
    with pytest.raises(asyncio.CancelledError):
        await retrying


@pytest.mark.parametrize(
    "retry_without_an_answer", [_retry_that_raises_another_error, _retry_whose_caller_is_cancelled]
)
@pytest.mark.asyncio
async def test_bounded_db_lookup_stays_stalled_past_the_stall_window_while_retries_keep_ending_without_an_answer(
    retry_without_an_answer: Callable[[DBLookupStallTracker], Awaitable[None]],
):
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    for _ in range(3):
        clock.now += 20
        await retry_without_an_answer(tracker)
    clock.now += 20

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 1, (
        f"{peak} of 5 lookups reached the stalled database together 80s after the last passed deadline "
        "and 20s after the last retry ended without an answer, exactly 1 must retry it"
    )


@pytest.mark.parametrize(("seconds_since_the_retry", "lookups_together"), [(29, 1), (31, 5)])
@pytest.mark.asyncio
async def test_bounded_db_lookup_counts_the_stall_window_from_the_last_retry_that_ended_without_an_answer(
    seconds_since_the_retry: int, lookups_together: int
):
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    clock.now += 20
    await _retry_that_raises_another_error(tracker)
    clock.now += seconds_since_the_retry

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == lookups_together, (
        f"{peak} of 5 lookups reached the database together {seconds_since_the_retry}s after the last retry "
        f"ended without an answer, a 30s stall window from that retry lets {lookups_together} of them through"
    )


@pytest.mark.asyncio
async def test_bounded_db_lookup_does_not_restart_the_stall_window_when_a_lookup_without_the_turn_raises_an_error():
    clock: Final = _FakeClock()
    tracker: Final = DBLookupStallTracker(clock=clock, window_seconds=30)
    older: Final = _HeldLookup()
    failing: Final = asyncio.create_task(
        bounded_db_lookup(older.fails_once_released(), name="older", deadline_seconds=5, tracker=tracker)
    )
    await asyncio.wait_for(older.started.wait(), timeout=5)
    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="stalled", deadline_seconds=0.05, tracker=tracker)
    clock.now += 20
    older.release.set()
    with pytest.raises(RuntimeError, match="the query failed"):
        await failing
    clock.now += 11

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 5, (
        f"{peak} of 5 lookups reached the database together 31s after the last passed deadline, "
        "the error of a lookup that never had the turn restarted the 30s stall window"
    )


@pytest.mark.asyncio
async def test_bounded_db_lookup_restarts_the_stall_window_when_a_lookup_without_the_turn_passes_its_deadline():
    clock: Final = _FakeClock()
    tracker: Final = DBLookupStallTracker(clock=clock, window_seconds=30)
    older: Final = asyncio.create_task(
        bounded_db_lookup(_never_answers(), name="older", deadline_seconds=0.2, tracker=tracker)
    )
    with pytest.raises(DBLookupDeadlineExceeded):
        await bounded_db_lookup(_never_answers(), name="stalled", deadline_seconds=0.05, tracker=tracker)
    clock.now += 20
    with pytest.raises(DBLookupDeadlineExceeded):
        await older
    clock.now += 20

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 1, (
        f"{peak} of 5 lookups reached the stalled database together 40s after the first passed deadline "
        "and 20s after an older lookup passed its own, exactly 1 must retry it"
    )


@pytest.mark.asyncio
async def test_bounded_db_lookup_records_no_stall_hit_and_still_takes_turns_after_a_retry_raises_another_error():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    clock.now += 20
    await _retry_that_raises_another_error(tracker)
    clock.now += 11

    assert tracker.stalled_within(30) is False, (
        "31s after the last passed deadline, a retry that raised another error counted as a new stalled lookup"
    )
    peak: Final = await _peak_of_five_concurrent_lookups(tracker)
    assert peak == 1, (
        f"{peak} of 5 lookups reached the stalled database together 11s after a retry ended without an answer, "
        "exactly 1 must retry it"
    )


@pytest.mark.asyncio
async def test_bounded_db_lookup_counts_the_stall_window_from_the_end_of_a_retry_and_not_from_its_start():
    clock: Final = _FakeClock()
    tracker: Final = await _stalled_tracker(clock, window_seconds=30)
    clock.now += 20
    retry: Final = _HeldLookup()
    retrying: Final = asyncio.create_task(
        bounded_db_lookup(retry.fails_once_released(), name="retry", deadline_seconds=5, tracker=tracker)
    )
    await asyncio.wait_for(retry.started.wait(), timeout=5)
    clock.now += 25
    retry.release.set()
    with pytest.raises(RuntimeError, match="the query failed"):
        await retrying
    clock.now += 15

    peak: Final = await _peak_of_five_concurrent_lookups(tracker)

    assert peak == 1, (
        f"{peak} of 5 lookups reached the stalled database together 40s after a retry started "
        "and 15s after it ended without an answer, exactly 1 must retry it"
    )
