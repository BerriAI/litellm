import asyncio
from typing import Final

import pytest

from litellm.proxy.guardrails.latency_added import CallBeside


def _request(*runs: object) -> dict[str, object]:
    return {"metadata": {"standard_logging_guardrail_information": list(runs)}}


def _runs(request: dict[str, object]) -> list:
    metadata: Final = request["metadata"]
    assert isinstance(metadata, dict)
    return metadata["standard_logging_guardrail_information"]


def test_a_during_run_that_outlasts_the_call_records_only_the_wait_past_its_end() -> None:
    beside: Final = CallBeside()
    beside.ended_at = 100.0
    request: Final = _request(
        {"guardrail_mode": "during_call", "end_time": 100.4, "duration": 1.6},
        {"guardrail_mode": "during_mcp_call", "end_time": 101.0, "duration": 1.6},
    )

    beside.record_latency_added(request)

    assert [run["latency_added"] for run in _runs(request)] == [pytest.approx(0.4), pytest.approx(1.0)]
    assert [run["duration"] for run in _runs(request)] == [1.6, 1.6]


def test_a_during_run_that_ends_before_the_call_adds_nothing() -> None:
    finished_after: Final = CallBeside()
    finished_after.ended_at = 100.0
    still_running: Final = CallBeside()
    early: Final = _request({"guardrail_mode": "during_call", "end_time": 99.0})
    unfinished: Final = _request({"guardrail_mode": "during_mcp_call", "end_time": 99.0})

    finished_after.record_latency_added(early)
    still_running.record_latency_added(unfinished)

    assert _runs(early)[0]["latency_added"] == 0.0
    assert _runs(unfinished)[0]["latency_added"] == 0.0


def test_a_during_run_that_starts_after_the_call_ended_counts_only_its_own_run() -> None:
    beside: Final = CallBeside()
    beside.ended_at = 100.0
    request: Final = _request(
        {"guardrail_mode": "during_call", "start_time": 99.0, "end_time": 100.3},
        {"guardrail_mode": "during_call", "start_time": 100.3, "end_time": 100.35},
    )

    beside.record_latency_added(request)

    assert [run["latency_added"] for run in _runs(request)] == [pytest.approx(0.3), pytest.approx(0.05)]


def test_runs_the_caller_waited_out_in_full_are_left_unstamped() -> None:
    beside: Final = CallBeside()
    beside.ended_at = 100.0
    request: Final = _request(
        {"guardrail_mode": "pre_call", "end_time": 101.0},
        {"guardrail_mode": "post_mcp_call", "end_time": 101.0},
        {"guardrail_mode": ["pre_call", "during_call"], "end_time": 101.0},
        {"guardrail_mode": "during_call"},
        "not-a-run",
    )

    beside.record_latency_added(request)

    assert all("latency_added" not in run for run in _runs(request)[:-1])
    assert _runs(request)[-1] == "not-a-run"


@pytest.mark.asyncio
async def test_the_watched_call_marks_when_it_ended() -> None:
    beside: Final = CallBeside()
    release: Final = asyncio.Event()
    call: Final = beside.watch(asyncio.create_task(release.wait()))
    assert beside.ended_at is None

    release.set()
    await asyncio.gather(call)

    assert beside.ended_at is not None
