import asyncio
from collections.abc import Callable
from typing import Final

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.latency_added import CallBeside, LoopTurn
from litellm.types.guardrails import GuardrailEventHooks, Mode

_CALL_END: Final = 4_000_000_000.0
_Hooks = GuardrailEventHooks | list[GuardrailEventHooks] | Mode


def _log(
    request: dict[str, object],
    mode: _Hooks,
    end_time: float | None,
    start_time: float | None = None,
    duration: float | None = None,
) -> None:
    CustomGuardrail(guardrail_name="scan", event_hook=mode).add_standard_logging_guardrail_information_to_request_data(
        guardrail_json_response={},
        request_data=request,
        guardrail_status="success",
        start_time=start_time,
        end_time=end_time,
        duration=duration,
    )


def _runs(request: dict[str, object]) -> list[dict[str, object]]:
    metadata: Final = request["metadata"]
    assert isinstance(metadata, dict)
    return metadata["standard_logging_guardrail_information"]


def _ended_call() -> CallBeside:
    beside: Final = CallBeside()
    beside.ended_at = _CALL_END
    return beside


async def _during(beside: CallBeside, *logs: Callable[[], None]) -> None:
    async def hook() -> None:
        for log in logs:
            log()

    await beside.start_during(hook())


@pytest.mark.asyncio
async def test_a_during_run_that_outlasts_the_call_records_only_the_wait_past_its_end() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    await _during(
        beside,
        lambda: _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.375, duration=1.625),
        lambda: _log(request, GuardrailEventHooks.during_mcp_call, _CALL_END + 1.0, duration=1.625),
    )
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.375, 1.0]
    assert [run["duration"] for run in _runs(request)] == [1.625, 1.625]


@pytest.mark.asyncio
async def test_a_during_run_that_ends_before_the_call_adds_nothing() -> None:
    early: Final[dict[str, object]] = {}
    unfinished: Final[dict[str, object]] = {}
    ended: Final = _ended_call()
    running: Final = CallBeside()

    await _during(ended, lambda: _log(early, GuardrailEventHooks.during_call, _CALL_END - 1.0))
    await _during(running, lambda: _log(unfinished, GuardrailEventHooks.during_mcp_call, _CALL_END - 1.0))
    ended.record_latency_added()
    running.record_latency_added()

    assert _runs(early)[0]["latency_added"] == 0.0
    assert _runs(unfinished)[0]["latency_added"] == 0.0


@pytest.mark.asyncio
async def test_a_during_run_that_starts_after_the_call_ended_counts_only_its_own_run() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    await _during(
        beside,
        lambda: _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.25, start_time=_CALL_END - 1.0),
        lambda: _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.3125, start_time=_CALL_END + 0.25),
    )
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.25, 0.0625]


@pytest.mark.asyncio
async def test_a_list_or_tag_mode_that_names_a_during_hook_counts_as_a_during_run() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    tagged: Final = Mode(tags={"beta": [GuardrailEventHooks.during_call]}, default=GuardrailEventHooks.pre_call)

    await _during(
        beside,
        lambda: _log(request, [GuardrailEventHooks.during_call], _CALL_END + 0.5),
        lambda: _log(
            request, [GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.during_mcp_call], _CALL_END + 0.25
        ),
        lambda: _log(request, tagged, _CALL_END + 0.75),
    )
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.5, 0.25, 0.75]


@pytest.mark.asyncio
async def test_runs_the_caller_waited_out_in_full_are_left_unstamped() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    tagged: Final = Mode(tags={"beta": GuardrailEventHooks.pre_call}, default=GuardrailEventHooks.post_call)

    await _during(
        beside,
        lambda: _log(request, GuardrailEventHooks.pre_call, _CALL_END + 1.0),
        lambda: _log(request, GuardrailEventHooks.post_mcp_call, _CALL_END + 1.0),
        lambda: _log(request, [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call], _CALL_END + 1.0),
        lambda: _log(request, tagged, _CALL_END + 1.0),
        lambda: _log(request, GuardrailEventHooks.during_call, None),
        lambda: _log(request, GuardrailEventHooks.during_call, 813.75, start_time=812.5, duration=1.25),
    )
    beside.record_latency_added()

    assert [run.get("latency_added") for run in _runs(request)] == [None] * 6


@pytest.mark.asyncio
async def test_runs_logged_outside_the_during_hook_task_are_left_unstamped() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    both: Final = [GuardrailEventHooks.during_call, GuardrailEventHooks.post_call]

    async def call() -> None:
        _log(request, both, _CALL_END - 0.5)

    _log(request, both, _CALL_END - 2.0)
    await _during(beside, lambda: _log(request, both, _CALL_END + 0.5))
    await beside.watch(asyncio.create_task(call()))
    beside.ended_at = _CALL_END
    beside.record_latency_added()

    assert [run.get("latency_added") for run in _runs(request)] == [None, 0.5, None]


@pytest.mark.asyncio
async def test_a_task_the_during_hook_left_running_adds_nothing_once_the_runs_are_stamped() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    stamped: Final = asyncio.Event()

    async def left_running() -> None:
        await stamped.wait()
        _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.5)

    tasks: Final[list[asyncio.Task[None]]] = []
    await _during(beside, lambda: tasks.append(asyncio.create_task(left_running())))
    beside.record_latency_added()
    stamped.set()
    await asyncio.gather(*tasks)
    beside.record_latency_added()

    assert _runs(request)[0].get("latency_added") is None


@pytest.mark.asyncio
async def test_a_run_that_never_lets_the_event_loop_turn_counts_in_full() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    _log(request, GuardrailEventHooks.pre_call, _CALL_END - 2.0, duration=0.1)
    recorded_before: Final = len(_runs(request))

    async def hook() -> None:
        turn: Final = LoopTurn()
        _log(request, GuardrailEventHooks.during_call, _CALL_END - 1.0, duration=0.8)
        turn.count_held_runs_in_full(request, recorded_before)

    await beside.start_during(hook())
    beside.record_latency_added()

    assert [run.get("latency_added") for run in _runs(request)] == [None, 0.8]


@pytest.mark.asyncio
async def test_a_run_that_lets_the_event_loop_turn_is_left_to_the_call_beside_it() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    async def hook() -> None:
        turn: Final = LoopTurn()
        await asyncio.sleep(0)
        _log(request, GuardrailEventHooks.during_call, _CALL_END - 1.0, duration=0.8)
        turn.count_held_runs_in_full(request, 0)

    await beside.start_during(hook())
    beside.record_latency_added()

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
