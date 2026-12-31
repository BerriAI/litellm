import threading
import time
from collections.abc import Callable, Hashable
from typing import Final, TypeAlias

import pytest

from litellm.integrations.prometheus_helpers.deployment_state_series import (
    DeploymentState,
    DeploymentStateSeries,
    DeploymentStateSeriesTracker,
)

HEALTHY: Final = DeploymentState.HEALTHY
PARTIAL_OUTAGE: Final = DeploymentState.PARTIAL_OUTAGE
COMPLETE_OUTAGE: Final = DeploymentState.COMPLETE_OUTAGE

Gauge: TypeAlias = dict[Hashable, DeploymentState]
ExportedLine: TypeAlias = Callable[[DeploymentStateSeries], Hashable]
StateChange: TypeAlias = Callable[[DeploymentStateSeriesTracker, DeploymentStateSeries], None]


def gauge_writer(
    gauge: Gauge,
    before_write: Callable[[DeploymentState], None] = lambda state: None,
    exported_line: ExportedLine = lambda series: series,
) -> Callable[[DeploymentState, object, object, object, object], None]:
    """Writes the gauge as the metric exports it: one value per exported line."""

    def write(
        state: DeploymentState, litellm_model_name: object, model_id: object, api_base: object, api_provider: object
    ) -> None:
        before_write(state)
        gauge[exported_line(DeploymentStateSeries(litellm_model_name, model_id, api_base, api_provider))] = state

    return write


def request_series(model_id: str, api_base: str = "https://api.example/v1") -> DeploymentStateSeries:
    return DeploymentStateSeries("gpt", model_id, api_base, "openai")


def group_series(model_id: str) -> DeploymentStateSeries:
    return DeploymentStateSeries("group", model_id, "", "openai")


class ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def without_model_id(series: DeploymentStateSeries) -> Hashable:
    """The line a series exports on under ``prometheus_exclude_labels: ["model_id"]``."""
    return (series.litellm_model_name, series.api_base, series.api_provider)


def tracker_on_a_clock() -> tuple[DeploymentStateSeriesTracker, Gauge, ManualClock]:
    gauge: Final[Gauge] = {}
    clock: Final = ManualClock()
    return DeploymentStateSeriesTracker(write=gauge_writer(gauge), clock=clock, wall_clock=clock), gauge, clock


def tracker_exporting_without_model_id() -> tuple[DeploymentStateSeriesTracker, Gauge, ManualClock]:
    gauge: Final[Gauge] = {}
    clock: Final = ManualClock()
    tracker: Final = DeploymentStateSeriesTracker(
        write=gauge_writer(gauge, exported_line=without_model_id),
        clock=clock,
        wall_clock=clock,
        exported_line=without_model_id,
    )
    return tracker, gauge, clock


SHARED_GROUP_LINE: Final = without_model_id(group_series("dep-a"))
SHARED_REQUEST_LINE: Final = without_model_id(request_series("dep-a"))


def cooled_down(
    cooldown_seconds: float | None,
) -> tuple[DeploymentStateSeriesTracker, Gauge, ManualClock, DeploymentStateSeries]:
    """dep-1 answered once on its request line, then cooled down for ``cooldown_seconds`` at 0."""
    tracker, gauge, clock = tracker_on_a_clock()
    chat: Final = request_series("dep-1")
    tracker.healthy(chat, sent_at=clock.now)
    tracker.complete_outage(group_series("dep-1"))
    if cooldown_seconds is not None:
        tracker.cooldown_lasts("dep-1", cooldown_seconds)
    return tracker, gauge, clock, chat


def succeeds_with_a_provider_call_sent_now(
    tracker: DeploymentStateSeriesTracker, series: DeploymentStateSeries
) -> None:
    tracker.healthy(series, sent_at=time.time())


class ContentionRecordingLock:
    def __init__(self, on_contention: threading.Event) -> None:
        self.contended: Final = threading.Event()
        self._on_contention = on_contention
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self.contended.set()
            self._on_contention.set()
            self._lock.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self._lock.release()


@pytest.mark.parametrize(
    ("blocked_state", "in_flight_change", "in_flight_series", "waiting_change", "waiting_series", "expected_gauge"),
    [
        pytest.param(
            HEALTHY,
            DeploymentStateSeriesTracker.healthy,
            request_series("dep-1"),
            DeploymentStateSeriesTracker.complete_outage,
            group_series("dep-1"),
            {request_series("dep-1"): HEALTHY, group_series("dep-1"): COMPLETE_OUTAGE},
            id="cooldown_waits_for_a_success_write",
        ),
        pytest.param(
            COMPLETE_OUTAGE,
            DeploymentStateSeriesTracker.complete_outage,
            group_series("dep-1"),
            succeeds_with_a_provider_call_sent_now,
            request_series("dep-1"),
            {group_series("dep-1"): HEALTHY, request_series("dep-1"): HEALTHY},
            id="success_waits_for_a_cooldown_write",
        ),
        pytest.param(
            PARTIAL_OUTAGE,
            DeploymentStateSeriesTracker.partial_outage,
            request_series("dep-1"),
            DeploymentStateSeriesTracker.complete_outage,
            group_series("dep-1"),
            {request_series("dep-1"): PARTIAL_OUTAGE, group_series("dep-1"): COMPLETE_OUTAGE},
            id="cooldown_waits_for_a_failure_write",
        ),
        pytest.param(
            COMPLETE_OUTAGE,
            DeploymentStateSeriesTracker.complete_outage,
            group_series("dep-1"),
            succeeds_with_a_provider_call_sent_now,
            group_series("dep-1"),
            {group_series("dep-1"): HEALTHY},
            id="success_on_the_group_line_waits_for_a_cooldown_write",
        ),
    ],
)
def test_a_write_in_flight_holds_back_the_next_state_change_of_the_deployment(
    blocked_state: DeploymentState,
    in_flight_change: StateChange,
    in_flight_series: DeploymentStateSeries,
    waiting_change: StateChange,
    waiting_series: DeploymentStateSeries,
    expected_gauge: Gauge,
) -> None:
    in_flight: Final = threading.Event()
    release: Final = threading.Event()
    second_settled: Final = threading.Event()
    gauge: Final[Gauge] = {}

    def block_on_the_blocked_state(state: DeploymentState) -> None:
        if state == blocked_state:
            in_flight.set()
            release.wait()

    def change_state_of_waiting_call() -> None:
        try:
            waiting_change(tracker, waiting_series)
        finally:
            second_settled.set()

    lock: Final = ContentionRecordingLock(second_settled)
    tracker: Final = DeploymentStateSeriesTracker(write=gauge_writer(gauge, block_on_the_blocked_state), lock=lock)
    first: Final = threading.Thread(target=in_flight_change, args=(tracker, in_flight_series), daemon=True)
    second: Final = threading.Thread(target=change_state_of_waiting_call, daemon=True)

    try:
        first.start()
        in_flight.wait()
        second.start()
        second_settled.wait()
    finally:
        release.set()
    first.join()
    second.join()

    assert lock.contended.is_set()
    assert gauge == expected_gauge


@pytest.mark.parametrize("request_outcome", [HEALTHY, PARTIAL_OUTAGE])
def test_a_cooldown_writes_two_on_its_group_line_and_leaves_the_request_lines_as_the_requests_wrote_them(
    request_outcome: DeploymentState,
) -> None:
    tracker, gauge, clock = tracker_on_a_clock()
    chat: Final = request_series("dep-1")
    other_deployment: Final = request_series("dep-2")
    tracker.healthy(other_deployment, sent_at=clock.now)
    (tracker.healthy if request_outcome == HEALTHY else tracker.partial_outage)(chat)

    tracker.complete_outage(group_series("dep-1"))

    assert gauge == {other_deployment: HEALTHY, chat: request_outcome, group_series("dep-1"): COMPLETE_OUTAGE}


@pytest.mark.parametrize("seconds_after_cooldown_start", [0.0, 4.9])
def test_requests_before_the_cooldown_ended_write_their_own_lines_and_leave_the_group_line_at_two(
    seconds_after_cooldown_start: float,
) -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    streaming: Final = request_series("dep-1", "https://api.example/v1/streaming")
    clock.now = seconds_after_cooldown_start

    tracker.partial_outage(streaming)
    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, streaming: PARTIAL_OUTAGE, group_series("dep-1"): COMPLETE_OUTAGE}


@pytest.mark.parametrize("seconds_after_cooldown_start", [4.9, 5.0, 86_400.0])
def test_a_failure_leaves_the_group_line_at_two_before_and_after_the_cooldown_ended(
    seconds_after_cooldown_start: float,
) -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = seconds_after_cooldown_start

    tracker.partial_outage(chat)

    assert gauge == {chat: PARTIAL_OUTAGE, group_series("dep-1"): COMPLETE_OUTAGE}


def test_the_first_success_after_the_cooldown_ended_clears_the_group_line_and_ends_the_cooldown() -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = 5.0
    tracker.partial_outage(chat)

    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY}

    tracker.partial_outage(group_series("dep-1"))

    assert gauge == {chat: HEALTHY, group_series("dep-1"): PARTIAL_OUTAGE}


def test_a_success_of_another_deployment_leaves_the_group_line_at_two() -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    other_deployment: Final = request_series("dep-2")
    clock.now = 5.0

    tracker.healthy(other_deployment, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, other_deployment: HEALTHY, group_series("dep-1"): COMPLETE_OUTAGE}


@pytest.mark.parametrize(
    "state_change", [DeploymentStateSeriesTracker.healthy, DeploymentStateSeriesTracker.partial_outage]
)
def test_a_request_labeled_like_the_group_line_before_the_cooldown_ended_leaves_it_at_two(
    state_change: StateChange,
) -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = 4.9

    state_change(tracker, group_series("dep-1"))

    assert gauge == {chat: HEALTHY, group_series("dep-1"): COMPLETE_OUTAGE}


def served_while_cooling_down(
    cooldown_seconds: float,
) -> tuple[DeploymentStateSeriesTracker, Gauge, ManualClock, DeploymentStateSeries]:
    """dep-1 answered once, then cooled down for ``cooldown_seconds`` at 0 under a router that still sends it requests."""
    tracker, gauge, clock = tracker_on_a_clock()
    chat: Final = request_series("dep-1")
    tracker.healthy(chat, sent_at=clock.now)
    clock.now = 1.0
    tracker.cooldown_lasts(
        "dep-1", cooldown_seconds, report=tracker.complete_outage(group_series("dep-1"), served_while_cooling=True)
    )
    return tracker, gauge, clock, chat


def test_a_success_sent_inside_the_cooldown_clears_the_group_line_of_a_deployment_served_while_cooling() -> None:
    tracker, gauge, clock, chat = served_while_cooling_down(cooldown_seconds=60.0)
    clock.now = 2.0

    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY}


@pytest.mark.parametrize(
    "sent_at", [pytest.param(0.5, id="sent_before_the_report"), pytest.param(None, id="no_provider_call")]
)
def test_a_success_not_sent_after_the_report_leaves_the_group_line_of_a_deployment_served_while_cooling_at_two(
    sent_at: float | None,
) -> None:
    tracker, gauge, clock, chat = served_while_cooling_down(cooldown_seconds=60.0)
    clock.now = 2.0

    tracker.healthy(chat, sent_at=sent_at)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): COMPLETE_OUTAGE}


def test_a_failure_inside_the_cooldown_leaves_the_group_line_of_a_deployment_served_while_cooling_at_two() -> None:
    tracker, gauge, clock, chat = served_while_cooling_down(cooldown_seconds=60.0)
    clock.now = 2.0

    tracker.partial_outage(chat)

    assert gauge == {chat: PARTIAL_OUTAGE, group_series("dep-1"): COMPLETE_OUTAGE}


def test_a_shared_group_line_stays_at_two_until_each_deployment_served_while_cooling_has_its_own_success() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    for model_id in ("dep-a", "dep-b"):
        tracker.cooldown_lasts(
            model_id, 60.0, report=tracker.complete_outage(group_series(model_id), served_while_cooling=True)
        )
    clock.now = 2.0

    tracker.healthy(request_series("dep-a"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE, SHARED_REQUEST_LINE: HEALTHY}

    clock.now = 3.0
    tracker.healthy(request_series("dep-b"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}


def test_a_cooldown_length_read_after_a_deployment_recovered_inside_its_cooldown_leaves_it_recovered() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    reports: Final = {
        model_id: tracker.complete_outage(group_series(model_id), served_while_cooling=True)
        for model_id in ("dep-a", "dep-b")
    }
    for model_id, report in reports.items():
        tracker.cooldown_lasts(model_id, 60.0, report=report)
    clock.now = 2.0
    tracker.healthy(request_series("dep-a"), sent_at=clock.now)
    tracker.cooldown_lasts("dep-a", 58.0, report=reports["dep-a"])
    clock.now = 3.0

    tracker.healthy(request_series("dep-b"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}


def test_a_cooldown_with_no_known_length_lasts_until_the_next_success() -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=None)
    clock.now = 86_400.0
    tracker.partial_outage(chat)

    assert gauge == {chat: PARTIAL_OUTAGE, group_series("dep-1"): COMPLETE_OUTAGE}

    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY}


def test_a_cooldown_whose_stored_cooldown_is_gone_ends_when_its_event_arrives() -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = 1.0
    tracker.cooldown_lasts("dep-1", 0.0)

    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY}


def test_a_new_cooldown_after_an_ended_one_holds_the_group_line_until_its_own_end() -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = 6.0
    tracker.partial_outage(chat)
    tracker.complete_outage(group_series("dep-1"))
    tracker.cooldown_lasts("dep-1", 5.0)
    clock.now = 10.9

    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = 11.0
    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY}


@pytest.mark.parametrize(
    ("reports", "known_end"),
    [
        pytest.param(((0.0, 5.0), (2.0, 10.0)), 12.0, id="written_again_with_a_later_end"),
        pytest.param(((0.0, 10.0), (4.0, 3.0)), 7.0, id="written_again_with_an_earlier_end"),
        pytest.param(((0.0, 10.0), (4.0, 3.0), (7.7, 10.0)), 17.7, id="written_again_after_the_earlier_one_ended"),
    ],
)
def test_a_cooldown_reported_again_ends_at_its_own_length(
    reports: tuple[tuple[float, float], ...], known_end: float
) -> None:
    tracker, gauge, clock = tracker_on_a_clock()
    chat: Final = request_series("dep-1")
    for reported_at, seconds in reports:
        clock.now = reported_at
        tracker.complete_outage(group_series("dep-1"))
        tracker.cooldown_lasts("dep-1", seconds)
    clock.now = known_end - 0.1

    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = known_end
    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY}


def test_a_length_given_for_an_earlier_report_after_a_later_one_keeps_the_later_end() -> None:
    tracker, gauge, clock = tracker_on_a_clock()
    chat: Final = request_series("dep-1")
    earlier: Final = tracker.complete_outage(group_series("dep-1"))
    clock.now = 2.0
    later: Final = tracker.complete_outage(group_series("dep-1"))
    tracker.cooldown_lasts("dep-1", 60.0, report=later)
    tracker.cooldown_lasts("dep-1", 3.0, report=earlier)
    clock.now = 61.9

    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = 62.0
    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY}


def test_a_cooldown_length_for_a_deployment_that_is_not_cooling_down_changes_nothing() -> None:
    tracker, gauge, clock = tracker_on_a_clock()
    chat: Final = request_series("dep-1")
    tracker.healthy(chat, sent_at=clock.now)

    tracker.cooldown_lasts("dep-1", 5.0)
    tracker.partial_outage(chat)

    assert gauge == {chat: PARTIAL_OUTAGE}


def test_a_group_line_two_deployments_hold_stays_at_two_until_the_success_after_the_longer_cooldown() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    for model_id, seconds in (("dep-a", 60.0), ("dep-b", 5.0)):
        tracker.complete_outage(group_series(model_id))
        tracker.cooldown_lasts(model_id, seconds)
    clock.now = 5.0

    tracker.healthy(request_series("dep-b"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE, SHARED_REQUEST_LINE: HEALTHY}

    clock.now = 59.9
    tracker.healthy(request_series("dep-b"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE, SHARED_REQUEST_LINE: HEALTHY}

    clock.now = 60.0
    tracker.healthy(request_series("dep-a"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}


def test_a_success_after_its_own_cooldown_clears_a_shared_group_line_once_no_holder_is_inside_its_cooldown() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    for model_id, seconds in (("dep-a", 5.0), ("dep-b", 10.0)):
        tracker.complete_outage(group_series(model_id))
        tracker.cooldown_lasts(model_id, seconds)
    clock.now = 10.0

    tracker.healthy(request_series("dep-b"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}

    tracker.partial_outage(group_series("dep-a"))

    assert gauge == {SHARED_GROUP_LINE: PARTIAL_OUTAGE, SHARED_REQUEST_LINE: HEALTHY}


def test_a_request_of_another_deployment_on_a_line_a_cooldown_holds_leaves_it_at_two() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    tracker.complete_outage(group_series("dep-a"))
    tracker.cooldown_lasts("dep-a", 5.0)

    tracker.healthy(group_series("dep-b"), sent_at=clock.now)
    tracker.partial_outage(group_series("dep-b"))

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE}


def test_a_deployment_that_recovered_while_another_held_its_line_clears_it_after_every_holders_end() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    for model_id, seconds in (("dep-a", 5.0), ("dep-b", 60.0)):
        tracker.complete_outage(group_series(model_id))
        tracker.cooldown_lasts(model_id, seconds)
    clock.now = 6.0
    tracker.healthy(request_series("dep-a"), sent_at=clock.now)
    clock.now = 59.9
    tracker.healthy(request_series("dep-a"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE, SHARED_REQUEST_LINE: HEALTHY}

    clock.now = 60.0
    tracker.healthy(request_series("dep-a"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}


def renamed_group_series(model_id: str) -> DeploymentStateSeries:
    return DeploymentStateSeries("renamed-group", model_id, "", "openai")


def test_a_deployment_cooled_down_again_under_another_line_holds_both_until_its_recovery_clears_them() -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = 6.0
    tracker.complete_outage(renamed_group_series("dep-1"))
    tracker.cooldown_lasts("dep-1", 5.0)
    clock.now = 10.9
    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {
        chat: HEALTHY,
        group_series("dep-1"): COMPLETE_OUTAGE,
        renamed_group_series("dep-1"): COMPLETE_OUTAGE,
    }

    clock.now = 11.0
    tracker.healthy(chat, sent_at=clock.now)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): HEALTHY, renamed_group_series("dep-1"): HEALTHY}


def test_a_recovery_clears_each_line_the_deployment_held_once_no_other_holder_of_that_line_is_inside_its_cooldown() -> (
    None
):
    tracker, gauge, clock = tracker_exporting_without_model_id()
    for model_id, seconds in (("dep-a", 5.0), ("dep-b", 60.0)):
        tracker.complete_outage(group_series(model_id))
        tracker.cooldown_lasts(model_id, seconds)
    clock.now = 6.0
    tracker.complete_outage(renamed_group_series("dep-a"))
    tracker.cooldown_lasts("dep-a", 5.0)
    renamed_line: Final = without_model_id(renamed_group_series("dep-a"))
    clock.now = 11.0
    tracker.healthy(request_series("dep-a"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE, renamed_line: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}

    clock.now = 60.0
    tracker.healthy(request_series("dep-a"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY, renamed_line: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}


@pytest.mark.parametrize(
    ("sent_at", "group_line"),
    [
        pytest.param(None, COMPLETE_OUTAGE, id="no_provider_call"),
        pytest.param(-1.0, COMPLETE_OUTAGE, id="sent_before_the_report"),
        pytest.param(0.0, HEALTHY, id="sent_with_the_report"),
        pytest.param(5.0, HEALTHY, id="sent_after_the_report"),
    ],
)
def test_only_a_success_whose_provider_call_started_after_the_report_recovers_the_deployment_after_the_known_end(
    sent_at: float | None, group_line: DeploymentState
) -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = 5.0

    tracker.healthy(chat, sent_at=sent_at)

    assert gauge == {chat: HEALTHY, group_series("dep-1"): group_line}


@pytest.mark.parametrize(
    ("seconds_after_cooldown_start", "group_line"),
    [pytest.param(4.9, COMPLETE_OUTAGE, id="before_the_known_end"), pytest.param(5.0, PARTIAL_OUTAGE, id="after_it")],
)
def test_a_failure_labeled_like_the_group_line_reads_one_on_it_once_the_known_end_passed(
    seconds_after_cooldown_start: float, group_line: DeploymentState
) -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = seconds_after_cooldown_start

    tracker.partial_outage(group_series("dep-1"))

    assert gauge == {chat: HEALTHY, group_series("dep-1"): group_line}


@pytest.mark.parametrize(
    "sent_at",
    [
        pytest.param(None, id="no_provider_call"),
        pytest.param(-1.0, id="sent_before_the_report"),
        pytest.param(5.0, id="sent_after_the_report"),
    ],
)
def test_a_success_labeled_like_the_group_line_after_the_known_end_clears_it_whenever_it_was_sent(
    sent_at: float | None,
) -> None:
    tracker, gauge, clock, chat = cooled_down(cooldown_seconds=5.0)
    clock.now = 5.0

    tracker.healthy(group_series("dep-1"), sent_at=sent_at)
    tracker.partial_outage(chat)

    assert gauge == {chat: PARTIAL_OUTAGE, group_series("dep-1"): HEALTHY}


def test_a_success_of_another_deployment_after_every_holders_end_clears_a_shared_line_whenever_it_was_sent() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    tracker.complete_outage(group_series("dep-a"))
    tracker.cooldown_lasts("dep-a", 5.0)
    clock.now = 4.9
    tracker.healthy(group_series("dep-b"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE}

    clock.now = 5.0
    tracker.healthy(group_series("dep-b"), sent_at=None)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY}

    tracker.partial_outage(group_series("dep-a"))

    assert gauge == {SHARED_GROUP_LINE: PARTIAL_OUTAGE}


def test_a_success_sent_before_another_holders_latest_report_leaves_their_shared_line_at_two() -> None:
    tracker, gauge, clock = tracker_exporting_without_model_id()
    tracker.complete_outage(group_series("dep-a"))
    tracker.cooldown_lasts("dep-a", 5.0)
    clock.now = 2.0
    tracker.complete_outage(group_series("dep-b"))
    tracker.cooldown_lasts("dep-b", 5.0)
    clock.now = 7.0

    tracker.healthy(request_series("dep-a"), sent_at=1.0)

    assert gauge == {SHARED_GROUP_LINE: COMPLETE_OUTAGE, SHARED_REQUEST_LINE: HEALTHY}

    tracker.healthy(request_series("dep-a"), sent_at=clock.now)

    assert gauge == {SHARED_GROUP_LINE: HEALTHY, SHARED_REQUEST_LINE: HEALTHY}
