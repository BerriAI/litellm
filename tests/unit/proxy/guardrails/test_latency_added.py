import asyncio
from typing import Final

import pytest

from litellm.proxy.guardrails.latency_added import CallBeside, LoopTurn, runs_recorded

_CALL_END: Final = 4_000_000_000.0


def _request(*runs: object) -> dict[str, object]:
    return {"metadata": {"standard_logging_guardrail_information": list(runs)}}


def _runs(request: dict[str, object]) -> list:
    metadata: Final = request["metadata"]
    assert isinstance(metadata, dict)
    return metadata["standard_logging_guardrail_information"]


def _ended_call() -> CallBeside:
    beside: Final = CallBeside()
    beside.ended_at = _CALL_END
    return beside


def test_a_during_run_that_outlasts_the_call_records_only_the_wait_past_its_end() -> None:
    request: Final = _request(
        {"guardrail_mode": "during_call", "end_time": _CALL_END + 0.375, "duration": 1.625},
        {"guardrail_mode": "during_mcp_call", "end_time": _CALL_END + 1.0, "duration": 1.625},
    )

    _ended_call().record_latency_added(request, 0)

    assert [run["latency_added"] for run in _runs(request)] == [0.375, 1.0]
    assert [run["duration"] for run in _runs(request)] == [1.625, 1.625]


def test_a_during_run_that_ends_before_the_call_adds_nothing() -> None:
    early: Final = _request({"guardrail_mode": "during_call", "end_time": _CALL_END - 1.0})
    unfinished: Final = _request({"guardrail_mode": "during_mcp_call", "end_time": _CALL_END - 1.0})

    _ended_call().record_latency_added(early, 0)
    CallBeside().record_latency_added(unfinished, 0)

    assert _runs(early)[0]["latency_added"] == 0.0
    assert _runs(unfinished)[0]["latency_added"] == 0.0


def test_a_during_run_that_starts_after_the_call_ended_counts_only_its_own_run() -> None:
    request: Final = _request(
        {"guardrail_mode": "during_call", "start_time": _CALL_END - 1.0, "end_time": _CALL_END + 0.25},
        {"guardrail_mode": "during_call", "start_time": _CALL_END + 0.25, "end_time": _CALL_END + 0.3125},
    )

    _ended_call().record_latency_added(request, 0)

    assert [run["latency_added"] for run in _runs(request)] == [0.25, 0.0625]


def test_a_list_or_tag_mode_that_names_a_during_hook_counts_as_a_during_run() -> None:
    request: Final = _request(
        {"guardrail_mode": ["during_call"], "end_time": _CALL_END + 0.5},
        {"guardrail_mode": ["pre_mcp_call", "during_mcp_call"], "end_time": _CALL_END + 0.25},
        {"guardrail_mode": {"tags": {"beta": ["during_call"]}, "default": "pre_call"}, "end_time": _CALL_END + 0.75},
    )

    _ended_call().record_latency_added(request, 0)

    assert [run["latency_added"] for run in _runs(request)] == [
        0.5,
        0.25,
        0.75,
    ]


def test_runs_the_caller_waited_out_in_full_are_left_unstamped() -> None:
    request: Final = _request(
        {"guardrail_mode": "pre_call", "end_time": _CALL_END + 1.0},
        {"guardrail_mode": "post_mcp_call", "end_time": _CALL_END + 1.0},
        {"guardrail_mode": ["pre_call", "post_call"], "end_time": _CALL_END + 1.0},
        {"guardrail_mode": {"tags": {"beta": "pre_call"}, "default": "post_call"}, "end_time": _CALL_END + 1.0},
        {"guardrail_mode": "during_call"},
        {"guardrail_mode": "during_call", "start_time": 812.5, "end_time": 813.75, "duration": 1.25},
        "not-a-run",
    )

    _ended_call().record_latency_added(request, 0)

    assert all("latency_added" not in run for run in _runs(request)[:-1])
    assert _runs(request)[-1] == "not-a-run"


def test_runs_recorded_before_the_during_hook_started_are_left_unstamped() -> None:
    request: Final = _request({"guardrail_mode": ["pre_call", "during_call"], "end_time": _CALL_END - 1.0})
    during_runs_from: Final = runs_recorded(request)
    _runs(request).append({"guardrail_mode": ["pre_call", "during_call"], "end_time": _CALL_END + 0.5})

    _ended_call().record_latency_added(request, during_runs_from)

    assert [run.get("latency_added") for run in _runs(request)] == [None, 0.5]


@pytest.mark.asyncio
async def test_a_run_that_never_lets_the_event_loop_turn_counts_in_full() -> None:
    request: Final = _request({"guardrail_mode": "pre_call", "end_time": _CALL_END - 2.0, "duration": 0.1})
    recorded_before: Final = runs_recorded(request)
    turn: Final = LoopTurn()
    _runs(request).append({"guardrail_mode": "during_call", "end_time": _CALL_END - 1.0, "duration": 0.8})

    turn.count_held_runs_in_full(request, recorded_before)
    _ended_call().record_latency_added(request, recorded_before)

    assert [run.get("latency_added") for run in _runs(request)] == [None, 0.8]


@pytest.mark.asyncio
async def test_a_run_that_lets_the_event_loop_turn_is_left_to_the_call_beside_it() -> None:
    request: Final = _request()
    turn: Final = LoopTurn()
    await asyncio.sleep(0)
    _runs(request).append({"guardrail_mode": "during_call", "end_time": _CALL_END - 1.0, "duration": 0.8})

    turn.count_held_runs_in_full(request, 0)
    _ended_call().record_latency_added(request, 0)

    assert _runs(request)[0]["latency_added"] == 0.0


@pytest.mark.asyncio
async def test_the_watched_call_marks_when_it_ended() -> None:
    beside: Final = CallBeside()
    release: Final = asyncio.Event()
    call: Final = beside.watch(asyncio.create_task(release.wait()))
    assert beside.ended_at is None

    release.set()
    await asyncio.gather(call)

    assert beside.ended_at is not None
