import threading
from collections.abc import Callable
from typing import Final, TypeAlias

import pytest

from litellm.integrations.prometheus_helpers.deployment_state_series import (
    MAX_SERIES_PER_DEPLOYMENT,
    MAX_TRACKED_DEPLOYMENTS,
    DeploymentState,
    DeploymentStateSeries,
    DeploymentStateSeriesTracker,
)

HEALTHY: Final = DeploymentState.HEALTHY
PARTIAL_OUTAGE: Final = DeploymentState.PARTIAL_OUTAGE
COMPLETE_OUTAGE: Final = DeploymentState.COMPLETE_OUTAGE

Gauge: TypeAlias = dict[DeploymentStateSeries, DeploymentState]
StateChange: TypeAlias = Callable[[DeploymentStateSeriesTracker, DeploymentStateSeries], None]


def gauge_writer(
    gauge: Gauge, before_write: Callable[[DeploymentState], None] = lambda state: None
) -> Callable[[DeploymentState, object, object, object, object], None]:
    def write(
        state: DeploymentState, litellm_model_name: object, model_id: object, api_base: object, api_provider: object
    ) -> None:
        before_write(state)
        gauge[DeploymentStateSeries(litellm_model_name, model_id, api_base, api_provider)] = state

    return write


def tracker_and_gauge() -> tuple[DeploymentStateSeriesTracker, Gauge]:
    gauge: Final[Gauge] = {}
    return DeploymentStateSeriesTracker(write=gauge_writer(gauge)), gauge


def request_series(model_id: str, api_base: str = "https://api.example/v1") -> DeploymentStateSeries:
    return DeploymentStateSeries("gpt", model_id, api_base, "openai")


def config_series(model_id: str) -> DeploymentStateSeries:
    return DeploymentStateSeries("group", model_id, "", "openai")


def distinct_series(count: int) -> list[DeploymentStateSeries]:
    return [request_series("dep-1", f"https://api.example/{index}") for index in range(count)]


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


def test_a_deployment_is_remembered_until_more_than_the_cap_of_deployments_were_seen() -> None:
    tracker, gauge = tracker_and_gauge()
    for index in range(MAX_TRACKED_DEPLOYMENTS):
        tracker.healthy(request_series(f"dep-{index}"))

    tracker.complete_outage(config_series("dep-0"))

    assert gauge == {
        **{request_series(f"dep-{index}"): HEALTHY for index in range(1, MAX_TRACKED_DEPLOYMENTS)},
        request_series("dep-0"): COMPLETE_OUTAGE,
        config_series("dep-0"): COMPLETE_OUTAGE,
    }


def test_the_deployment_unused_for_longest_is_forgotten_first() -> None:
    tracker, gauge = tracker_and_gauge()
    tracker.healthy(request_series("busy"))
    for index in range(MAX_TRACKED_DEPLOYMENTS - 1):
        tracker.healthy(request_series(f"dep-{index}"))
    tracker.healthy(request_series("busy"))
    tracker.healthy(request_series("newest"))

    tracker.complete_outage(config_series("busy"))
    tracker.complete_outage(config_series("dep-0"))

    assert gauge == {
        **{request_series(f"dep-{index}"): HEALTHY for index in range(MAX_TRACKED_DEPLOYMENTS - 1)},
        request_series("busy"): COMPLETE_OUTAGE,
        config_series("busy"): COMPLETE_OUTAGE,
        request_series("newest"): HEALTHY,
        config_series("dep-0"): COMPLETE_OUTAGE,
    }


def test_a_cooldown_marks_only_the_most_recent_series_of_a_deployment() -> None:
    tracker, gauge = tracker_and_gauge()
    failing: Final = distinct_series(MAX_SERIES_PER_DEPLOYMENT + 3)
    for series in failing:
        tracker.partial_outage(series)

    tracker.complete_outage(config_series("dep-1"))

    assert gauge == {
        **{series: PARTIAL_OUTAGE for series in failing[:-MAX_SERIES_PER_DEPLOYMENT]},
        **{series: COMPLETE_OUTAGE for series in failing[-MAX_SERIES_PER_DEPLOYMENT:]},
        config_series("dep-1"): COMPLETE_OUTAGE,
    }


def test_repeated_failures_of_one_series_do_not_push_another_series_out_of_the_cooldown() -> None:
    tracker, gauge = tracker_and_gauge()
    first, repeating = request_series("dep-1", "first"), request_series("dep-1", "repeating")
    tracker.partial_outage(first)
    for _ in range(MAX_SERIES_PER_DEPLOYMENT + 2):
        tracker.partial_outage(repeating)

    tracker.complete_outage(config_series("dep-1"))

    assert gauge == {first: COMPLETE_OUTAGE, repeating: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}


def test_a_success_under_a_new_label_clears_every_series_a_full_cooldown_marked() -> None:
    tracker, gauge = tracker_and_gauge()
    failing: Final = distinct_series(MAX_SERIES_PER_DEPLOYMENT)
    for series in failing:
        tracker.partial_outage(series)
    tracker.complete_outage(config_series("dep-1"))
    recovered: Final = request_series("dep-1", "https://api.example/recovered")

    tracker.healthy(recovered)

    assert gauge == {**{series: HEALTHY for series in failing}, recovered: HEALTHY, config_series("dep-1"): HEALTHY}


def test_no_series_stays_at_two_after_recovery_when_a_cooldown_saw_more_labels_than_it_tracks() -> None:
    tracker, gauge = tracker_and_gauge()
    labels: Final = distinct_series(MAX_SERIES_PER_DEPLOYMENT + 1)
    for series in labels[:MAX_SERIES_PER_DEPLOYMENT]:
        tracker.partial_outage(series)
    tracker.complete_outage(config_series("dep-1"))
    tracker.partial_outage(labels[-1])

    tracker.healthy(labels[-1])

    assert gauge == {
        **{series: PARTIAL_OUTAGE for series in labels[:2]},
        **{series: HEALTHY for series in labels[2:]},
        config_series("dep-1"): HEALTHY,
    }


def test_a_series_dropped_during_a_cooldown_stays_at_one_through_a_second_cooldown() -> None:
    tracker, gauge = tracker_and_gauge()
    labels: Final = distinct_series(MAX_SERIES_PER_DEPLOYMENT + 1)
    for series in labels[:MAX_SERIES_PER_DEPLOYMENT]:
        tracker.partial_outage(series)
    tracker.complete_outage(config_series("dep-1"))
    tracker.partial_outage(labels[-1])

    tracker.complete_outage(config_series("dep-1"))

    assert gauge == {
        **{series: PARTIAL_OUTAGE for series in labels[:2]},
        **{series: COMPLETE_OUTAGE for series in labels[2:]},
        config_series("dep-1"): COMPLETE_OUTAGE,
    }


def test_failures_beyond_the_series_cap_outside_a_cooldown_leave_the_older_series_at_one() -> None:
    tracker, gauge = tracker_and_gauge()
    labels: Final = distinct_series(MAX_SERIES_PER_DEPLOYMENT + 1)
    for series in labels:
        tracker.partial_outage(series)

    assert gauge == {series: PARTIAL_OUTAGE for series in labels}


def test_a_deployment_pushed_out_of_the_tracker_keeps_the_state_its_requests_last_reported() -> None:
    tracker, gauge = tracker_and_gauge()
    failing: Final = request_series("failing")
    tracker.partial_outage(failing)
    for index in range(MAX_TRACKED_DEPLOYMENTS):
        tracker.healthy(request_series(f"dep-{index}"))

    assert gauge == {
        failing: PARTIAL_OUTAGE,
        **{request_series(f"dep-{index}"): HEALTHY for index in range(MAX_TRACKED_DEPLOYMENTS)},
    }


def test_a_cooling_deployment_stays_at_two_and_recovers_after_other_deployments_fill_the_tracker() -> None:
    tracker, gauge = tracker_and_gauge()
    chat: Final = request_series("cooling")
    responses: Final = request_series("cooling", "https://api.example/v1/responses")
    tracker.healthy(chat)
    tracker.partial_outage(responses)
    tracker.complete_outage(config_series("cooling"))
    for index in range(MAX_TRACKED_DEPLOYMENTS + 1):
        tracker.healthy(request_series(f"dep-{index}"))
    during_cooldown: Final = {chat: gauge[chat], responses: gauge[responses]}

    tracker.healthy(chat)

    assert during_cooldown == {chat: COMPLETE_OUTAGE, responses: COMPLETE_OUTAGE}
    assert (gauge[chat], gauge[responses]) == (HEALTHY, HEALTHY)


def test_the_oldest_cooldown_still_clears_every_series_it_marked_after_more_than_the_cap_cooled_down() -> None:
    tracker, gauge = tracker_and_gauge()
    chat: Final = request_series("oldest")
    responses: Final = request_series("oldest", "https://api.example/v1/responses")
    tracker.healthy(chat)
    tracker.partial_outage(responses)
    tracker.complete_outage(config_series("oldest"))
    for index in range(MAX_TRACKED_DEPLOYMENTS):
        tracker.complete_outage(config_series(f"dep-{index}"))
    during_cooldown: Final = {chat: gauge[chat], responses: gauge[responses]}

    tracker.healthy(chat)

    assert during_cooldown == {chat: COMPLETE_OUTAGE, responses: COMPLETE_OUTAGE}
    assert (gauge[chat], gauge[responses]) == (HEALTHY, HEALTHY)


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("blocked_state", "in_flight_change", "in_flight_series", "waiting_change", "waiting_series", "expected_gauge"),
    [
        pytest.param(
            HEALTHY,
            DeploymentStateSeriesTracker.healthy,
            request_series("dep-1"),
            DeploymentStateSeriesTracker.complete_outage,
            config_series("dep-1"),
            {request_series("dep-1"): COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE},
            id="cooldown_waits_for_a_success_write",
        ),
        pytest.param(
            COMPLETE_OUTAGE,
            DeploymentStateSeriesTracker.complete_outage,
            config_series("dep-1"),
            DeploymentStateSeriesTracker.healthy,
            request_series("dep-1"),
            {config_series("dep-1"): HEALTHY, request_series("dep-1"): HEALTHY},
            id="success_waits_for_a_cooldown_write",
        ),
        pytest.param(
            PARTIAL_OUTAGE,
            DeploymentStateSeriesTracker.partial_outage,
            request_series("dep-1"),
            DeploymentStateSeriesTracker.complete_outage,
            config_series("dep-1"),
            {request_series("dep-1"): COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE},
            id="cooldown_waits_for_a_failure_write",
        ),
        pytest.param(
            COMPLETE_OUTAGE,
            DeploymentStateSeriesTracker.complete_outage,
            config_series("dep-1"),
            DeploymentStateSeriesTracker.partial_outage,
            request_series("dep-1"),
            {config_series("dep-1"): COMPLETE_OUTAGE, request_series("dep-1"): COMPLETE_OUTAGE},
            id="failure_waits_for_a_cooldown_write",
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


class ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def cooled_chat_and_streaming(
    cooldown_seconds: float | None,
) -> tuple[DeploymentStateSeriesTracker, Gauge, ManualClock, DeploymentStateSeries, DeploymentStateSeries]:
    gauge: Final[Gauge] = {}
    clock: Final = ManualClock()
    tracker: Final = DeploymentStateSeriesTracker(write=gauge_writer(gauge), clock=clock, wall_clock=clock)
    chat: Final = request_series("dep-1")
    streaming: Final = request_series("dep-1", "https://api.example/v1/streaming")
    tracker.healthy(chat)
    tracker.partial_outage(streaming)
    tracker.complete_outage(config_series("dep-1"))
    if cooldown_seconds is not None:
        tracker.cooldown_lasts("dep-1", cooldown_seconds)
    return tracker, gauge, clock, chat, streaming


def test_a_failure_after_the_cooldown_ended_is_a_partial_outage_on_every_series_the_cooldown_marked() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    clock.now = 5.0

    tracker.partial_outage(chat)

    assert gauge == {chat: PARTIAL_OUTAGE, streaming: PARTIAL_OUTAGE, config_series("dep-1"): PARTIAL_OUTAGE}

    tracker.healthy(chat)

    assert gauge == {chat: HEALTHY, streaming: HEALTHY, config_series("dep-1"): HEALTHY}


@pytest.mark.parametrize(
    ("seconds_after_cooldown_start", "still_marked"),
    [
        pytest.param(4.9, COMPLETE_OUTAGE, id="cooldown_running"),
        pytest.param(5.0, PARTIAL_OUTAGE, id="cooldown_ended"),
    ],
)
def test_a_series_pushed_out_of_a_cooldowns_marks_reads_one(
    seconds_after_cooldown_start: float, still_marked: DeploymentState
) -> None:
    gauge: Final[Gauge] = {}
    clock: Final = ManualClock()
    tracker: Final = DeploymentStateSeriesTracker(write=gauge_writer(gauge), clock=clock)
    labels: Final = distinct_series(MAX_SERIES_PER_DEPLOYMENT + 1)
    for series in labels[:MAX_SERIES_PER_DEPLOYMENT]:
        tracker.partial_outage(series)
    tracker.complete_outage(config_series("dep-1"))
    tracker.cooldown_lasts("dep-1", 5.0)
    clock.now = seconds_after_cooldown_start

    tracker.partial_outage(labels[-1])

    assert gauge == {
        **{series: PARTIAL_OUTAGE for series in labels[:2]},
        **{series: still_marked for series in labels[2:]},
        config_series("dep-1"): still_marked,
    }


def test_a_failure_before_the_cooldown_ended_keeps_every_series_the_cooldown_marked_at_two() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    clock.now = 4.9

    tracker.partial_outage(chat)

    assert gauge == {chat: COMPLETE_OUTAGE, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}


def test_a_success_before_the_cooldown_ended_leaves_every_series_the_cooldown_marked_at_two() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    clock.now = 4.9

    tracker.healthy(chat)

    assert gauge == {chat: COMPLETE_OUTAGE, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = 5.0
    tracker.healthy(chat)

    assert gauge == {chat: HEALTHY, streaming: HEALTHY, config_series("dep-1"): HEALTHY}


def test_a_success_under_a_new_label_before_the_cooldown_ended_writes_nothing() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    cached: Final = request_series("dep-1", "https://api.example/v1/cached")
    clock.now = 4.9

    tracker.healthy(cached)

    assert gauge == {chat: COMPLETE_OUTAGE, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}


def test_a_success_clears_a_cooldown_with_no_known_length() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=None)

    tracker.healthy(chat)

    assert gauge == {chat: HEALTHY, streaming: HEALTHY, config_series("dep-1"): HEALTHY}


def test_a_cooldown_with_no_known_length_lasts_until_the_next_success() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=None)
    clock.now = 86_400.0

    tracker.partial_outage(chat)

    assert gauge == {chat: COMPLETE_OUTAGE, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}


def test_a_new_cooldown_after_an_ended_one_marks_the_same_series_again() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    clock.now = 5.0
    tracker.partial_outage(chat)

    tracker.complete_outage(config_series("dep-1"))
    tracker.cooldown_lasts("dep-1", 5.0)
    tracker.partial_outage(chat)

    assert gauge == {chat: COMPLETE_OUTAGE, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = 10.0
    tracker.healthy(chat)

    assert gauge == {chat: HEALTHY, streaming: HEALTHY, config_series("dep-1"): HEALTHY}


@pytest.mark.parametrize(
    ("sent_at", "request_state"),
    [
        pytest.param(-1.0, COMPLETE_OUTAGE, id="in_flight_when_reported"),
        pytest.param(0.5, HEALTHY, id="sent_after_the_report"),
    ],
)
def test_a_success_sent_after_the_cooldown_report_clears_only_its_own_series_before_the_cooldown_ended(
    sent_at: float, request_state: DeploymentState
) -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    clock.now = 4.9

    tracker.healthy(chat, sent_at=sent_at)

    assert gauge == {chat: request_state, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}


def test_a_failure_sent_after_the_cooldown_report_reads_one_on_its_own_series_and_leaves_the_cooldown_running() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    clock.now = 1.0

    tracker.partial_outage(chat, sent_at=0.5)
    tracker.healthy(streaming)

    assert gauge == {chat: PARTIAL_OUTAGE, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = 5.0
    tracker.healthy(streaming)

    assert gauge == {chat: HEALTHY, streaming: HEALTHY, config_series("dep-1"): HEALTHY}


@pytest.mark.parametrize(
    "state_change", [DeploymentStateSeriesTracker.healthy, DeploymentStateSeriesTracker.partial_outage]
)
def test_a_request_labeled_like_the_reported_series_leaves_it_at_two_before_the_cooldown_ended(
    state_change: Callable[[DeploymentStateSeriesTracker, DeploymentStateSeries, float | None], None],
) -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    clock.now = 4.9

    state_change(tracker, config_series("dep-1"), 0.5)

    assert gauge == {chat: COMPLETE_OUTAGE, streaming: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}


def test_failures_under_more_labels_than_a_cooldown_tracks_leave_the_reported_series_at_two() -> None:
    tracker, gauge, clock, chat, streaming = cooled_chat_and_streaming(cooldown_seconds=5.0)
    failing: Final = distinct_series(MAX_SERIES_PER_DEPLOYMENT + 2)
    clock.now = 1.0

    for series in failing:
        tracker.partial_outage(series)

    assert gauge[config_series("dep-1")] == COMPLETE_OUTAGE
    assert [gauge[series] for series in failing] == [
        *[PARTIAL_OUTAGE] * 3,
        *[COMPLETE_OUTAGE] * (MAX_SERIES_PER_DEPLOYMENT - 1),
    ]


def test_a_cooldown_reported_again_after_an_earlier_one_ended_ends_by_the_first_deadline_still_running() -> None:
    gauge: Final[Gauge] = {}
    clock: Final = ManualClock()
    tracker: Final = DeploymentStateSeriesTracker(write=gauge_writer(gauge), clock=clock, wall_clock=clock)
    chat: Final = request_series("dep-1")
    tracker.healthy(chat)
    for reported_at, seconds in ((0.0, 10.0), (4.0, 3.0), (7.7, 10.0)):
        clock.now = reported_at
        tracker.complete_outage(config_series("dep-1"))
        tracker.cooldown_lasts("dep-1", seconds)
    clock.now = 9.9

    tracker.healthy(chat)

    assert gauge == {chat: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = 10.0
    tracker.healthy(chat)

    assert gauge == {chat: HEALTHY, config_series("dep-1"): HEALTHY}


@pytest.mark.parametrize(
    ("reports", "known_end"),
    [
        pytest.param(((0.0, 5.0), (2.0, 10.0)), 12.0, id="written_again_with_a_later_end"),
        pytest.param(((0.0, 10.0), (4.0, 3.0)), 7.0, id="written_again_with_an_earlier_end"),
    ],
)
def test_a_cooldown_whose_length_replaces_the_earlier_ones_ends_at_the_latest_length(
    reports: tuple[tuple[float, float], ...], known_end: float
) -> None:
    gauge: Final[Gauge] = {}
    clock: Final = ManualClock()
    tracker: Final = DeploymentStateSeriesTracker(write=gauge_writer(gauge), clock=clock, wall_clock=clock)
    chat: Final = request_series("dep-1")
    tracker.healthy(chat)
    for reported_at, seconds in reports:
        clock.now = reported_at
        tracker.complete_outage(config_series("dep-1"))
        tracker.cooldown_lasts("dep-1", seconds, replaces_earlier=True)
    clock.now = known_end - 0.1

    tracker.healthy(chat)

    assert gauge == {chat: COMPLETE_OUTAGE, config_series("dep-1"): COMPLETE_OUTAGE}

    clock.now = known_end
    tracker.healthy(chat)

    assert gauge == {chat: HEALTHY, config_series("dep-1"): HEALTHY}


def test_a_cooldown_length_for_a_deployment_that_is_not_cooling_down_changes_nothing() -> None:
    gauge: Final[Gauge] = {}
    clock: Final = ManualClock()
    tracker: Final = DeploymentStateSeriesTracker(write=gauge_writer(gauge), clock=clock)
    chat: Final = request_series("dep-1")
    tracker.healthy(chat)

    tracker.cooldown_lasts("dep-1", 5.0)
    tracker.partial_outage(chat)

    assert gauge == {chat: PARTIAL_OUTAGE}
