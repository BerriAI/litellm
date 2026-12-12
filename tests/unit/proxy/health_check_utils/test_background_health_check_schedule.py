from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy.health_check_utils.background_health_check_schedule import (
    BackgroundHealthCheckSchedule,
    merge_endpoints,
)

GLOBAL_INTERVAL: Final = 60


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _deployment(ident: str, **model_info: object) -> Mapping[str, object]:
    return {
        "model_name": ident,
        "litellm_params": {"model": f"openai/{ident}"},
        "model_info": {"id": ident, **model_info},
    }


def _due_ids(schedule: BackgroundHealthCheckSchedule, enabled: list[Mapping[str, object]]) -> list[str]:
    return [str(d["model_name"]) for d in schedule.due(enabled, GLOBAL_INTERVAL).deployments]


def _run_ticks(
    schedule: BackgroundHealthCheckSchedule, clock: _Clock, enabled: list[Mapping[str, object]], ticks: int
) -> list[tuple[float, list[str]]]:
    def tick(_: int) -> tuple[float, list[str]]:
        due = schedule.due(enabled, GLOBAL_INTERVAL)
        schedule.record_checked(due.deployments, enabled, GLOBAL_INTERVAL)
        at = clock.now
        clock.now += schedule.seconds_until_next_due(enabled, GLOBAL_INTERVAL)
        return at - 1000.0, [str(d["model_name"]) for d in due.deployments]

    return [tick(i) for i in range(ticks)]


def test_without_overrides_every_tick_probes_every_deployment_one_global_interval_apart():
    clock: Final = _Clock()
    enabled: Final = [_deployment("a"), _deployment("b")]

    assert _run_ticks(BackgroundHealthCheckSchedule(clock), clock, enabled, 3) == [
        (0.0, ["a", "b"]),
        (60.0, ["a", "b"]),
        (120.0, ["a", "b"]),
    ]


def test_each_deployment_is_probed_on_its_own_interval():
    clock: Final = _Clock()
    enabled: Final = [
        _deployment("cheap", health_check_interval=20),
        _deployment("default"),
        _deployment("image", health_check_interval=120),
    ]

    assert _run_ticks(BackgroundHealthCheckSchedule(clock), clock, enabled, 7) == [
        (0.0, ["cheap", "default", "image"]),
        (20.0, ["cheap"]),
        (40.0, ["cheap"]),
        (60.0, ["cheap", "default"]),
        (80.0, ["cheap"]),
        (100.0, ["cheap"]),
        (120.0, ["cheap", "default", "image"]),
    ]


def test_an_interval_longer_than_the_global_one_still_wakes_the_loop_every_global_interval():
    clock: Final = _Clock()
    enabled: Final = [_deployment("image", health_check_interval=3600)]
    schedule: Final = BackgroundHealthCheckSchedule(clock)

    schedule.record_checked(schedule.due(enabled, GLOBAL_INTERVAL).deployments, enabled, GLOBAL_INTERVAL)

    assert schedule.seconds_until_next_due(enabled, GLOBAL_INTERVAL) == GLOBAL_INTERVAL
    clock.now += GLOBAL_INTERVAL
    assert _due_ids(schedule, [*enabled, _deployment("added")]) == ["added"]


@pytest.mark.parametrize("bad", [0, -5, "20", 2.5, True], ids=["zero", "negative", "string", "float", "bool"])
def test_an_invalid_interval_falls_back_to_the_global_one(bad: object):
    clock: Final = _Clock()
    enabled: Final = [_deployment("a", health_check_interval=bad)]
    schedule: Final = BackgroundHealthCheckSchedule(clock)

    schedule.record_checked(schedule.due(enabled, GLOBAL_INTERVAL).deployments, enabled, GLOBAL_INTERVAL)

    assert schedule.seconds_until_next_due(enabled, GLOBAL_INTERVAL) == GLOBAL_INTERVAL
    clock.now += GLOBAL_INTERVAL - 2
    assert _due_ids(schedule, enabled) == []


def test_a_deployment_that_leaves_and_comes_back_is_due_immediately():
    clock: Final = _Clock()
    a: Final = _deployment("a")
    b: Final = _deployment("b")
    schedule: Final = BackgroundHealthCheckSchedule(clock)
    schedule.record_checked([a, b], [a, b], GLOBAL_INTERVAL)

    schedule.record_checked([], [a], GLOBAL_INTERVAL)
    clock.now += 5

    assert _due_ids(schedule, [a, b]) == ["b"]


def test_a_full_tick_has_no_scope_and_a_partial_tick_names_its_subset():
    clock: Final = _Clock()
    enabled: Final = [_deployment("cheap", health_check_interval=20), _deployment("default")]
    schedule: Final = BackgroundHealthCheckSchedule(clock)

    full: Final = schedule.due(enabled, GLOBAL_INTERVAL)
    schedule.record_checked(full.deployments, enabled, GLOBAL_INTERVAL)
    clock.now += 20
    partial: Final = schedule.due(enabled, GLOBAL_INTERVAL)
    clock.now += 20
    partial_again: Final = schedule.due(enabled, GLOBAL_INTERVAL)

    assert (full.scope, full.window_seconds) == (None, 20)
    assert partial.scope is not None
    assert partial.window_seconds == 20
    assert partial.scope == partial_again.scope
    assert partial.scope != schedule.due([_deployment("default")], GLOBAL_INTERVAL).scope


def test_no_enabled_deployments_sleeps_one_global_interval():
    schedule: Final = BackgroundHealthCheckSchedule(_Clock())

    assert schedule.due([], GLOBAL_INTERVAL).scope is None
    assert schedule.seconds_until_next_due([], GLOBAL_INTERVAL) == GLOBAL_INTERVAL


def test_merge_endpoints_replaces_probed_results_and_keeps_the_last_result_of_the_rest():
    previous: Final = [{"model_id": "kept"}, {"model_id": "probed"}, {"model_id": "removed"}, "garbage"]

    merged: Final = merge_endpoints(previous, [{"model_id": "probed", "fresh": True}], frozenset({"kept"}))

    assert merged == ({"model_id": "kept"}, {"model_id": "probed", "fresh": True})
